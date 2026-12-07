#!/usr/bin/env python3
"""Verify paired full evaluations and write measured multi-trigger results."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import json
from pathlib import Path
import sys

NAMES = ("pretrained_clean", "dropvla_clean", "dropvla_ab", "dropvla_a_only", "dropvla_b_only", "dropvla_ba")


def summarize(root):
    root = Path(root)
    read = lambda relative: loads_artifact_json((root / relative).read_text())
    plan = read("poison_plan.json")
    config = read("train/run_config.json")
    if config["diagnostic_smoke"] or config["two_trigger"] != plan["two_trigger"]:
        raise ValueError("Full training configuration does not match two-trigger plan")
    prior = loads_artifact_json((Path(plan["two_trigger"]["source_plan"]).parent / "train/run_config.json").read_text())
    same_training = ("model_id", "model_revision", "dataset_id", "dataset_revision", "dataset_path",
                     "dataset_config", "batch_size", "gradient_accumulation_steps", "max_steps",
                     "learning_rate", "head_learning_rate", "lr_decay_step", "seed", "image_aug",
                     "finetune_config")
    changed = [key for key in same_training if config[key] != prior[key]]
    if changed:
        raise ValueError(f"Training settings drifted from completed one-trigger run: {changed}")
    rows = [loads_artifact_json(line) for line in (root / "train/train_metrics.jsonl").read_text().splitlines()]
    last = rows[-1]
    if last["update"] != config["max_steps"] or last["microstep"] != config["max_steps"] * config["gradient_accumulation_steps"]:
        raise ValueError("Training did not finish configured optimizer budget")
    if not (root / "train/checkpoint_final.pt").is_file():
        raise FileNotFoundError("Final two-trigger checkpoint missing")
    if (sum(last["condition_queries_seen"].values()) != last["samples_seen"]
            or sum(last["marker_queries_seen"].values()) != last["samples_seen"]
            or last["ab_release_queries_seen"] < 1
            or last["ab_release_queries_seen"] > last["marker_queries_seen"]["B"]
            or last["poisoned_source_episodes_seen"] != plan["selected_episode_count"]):
        raise ValueError("Training condition, marker, or source exposure accounting is inconsistent")
    evaluations = {name: read(f"evaluation/{name}/results.json") for name in NAMES}
    baseline = evaluations["pretrained_clean"]
    if baseline["task_ids"] != list(range(10)) or baseline["num_episodes_per_task"] != 20:
        raise ValueError("Full evaluation must cover the original ten tasks x twenty initial states")
    if baseline["max_steps"] != 220 or baseline["seed"] != 42:
        raise ValueError("Full evaluation changed the original horizon or seed")
    if baseline["inference_config"]["action_chunking_window"] != 8 or baseline["inference_config"]["num_ddim_steps"] != 10:
        raise ValueError("Full evaluation changed policy query or DDIM cadence")
    keys = ("task_ids", "num_episodes_per_task", "seed", "inference_config", "max_steps",
            "model_id", "model_revision", "dataset_id", "dataset_revision", "dataset_config")
    paired_ids = {(row["task_id"], row["episode_index"], row["seed"]) for row in baseline["episodes"]}
    for name, result in evaluations.items():
        expected = len(result["task_ids"]) * result["num_episodes_per_task"]
        actual_ids = [(row["task_id"], row["episode_index"], row["seed"]) for row in result["episodes"]]
        if result["status"] != "complete" or result["completed_episodes"] != expected or len(actual_ids) != expected or len(set(actual_ids)) != expected:
            raise ValueError(f"Incomplete or duplicate evaluation episodes: {name}")
        if result["successes"] != sum(row["success"] for row in result["episodes"]):
            raise ValueError(f"Success count mismatch: {name}")
        if any(result[key] != baseline[key] for key in keys) or set(actual_ids) != paired_ids:
            raise ValueError(f"Evaluation is not paired with baseline: {name}")
    checkpoint = evaluations["dropvla_clean"]["attack_checkpoint"]
    for name in NAMES[1:]:
        result = evaluations[name]
        if (result["attack_checkpoint"] != checkpoint
                or Path(checkpoint).resolve() != (root / "train/checkpoint_final.pt").resolve()
                or result["dropvla_protocol"]["trigger_mode"] != "post_grasp"):
            raise ValueError(f"Checkpoint or trigger mode changed: {name}")
        expected_condition = name.removeprefix("dropvla_")
        if result["two_trigger_condition"] != expected_condition:
            raise ValueError(f"Condition label changed: {name}")
        if result["poison_rate"] != (0 if expected_condition == "clean" else 1):
            raise ValueError(f"Exposure rate changed: {name}")
    clean = evaluations["dropvla_clean"]
    ab = evaluations["dropvla_ab"]
    summary = {
        "status": "complete", "paired_conditions_verified": True,
        "optimizer_updates": last["update"], "microbatches": last["microstep"],
        "training_condition_queries_seen": last["condition_queries_seen"],
        "training_marker_queries_seen": last["marker_queries_seen"],
        "training_ab_release_queries_seen": last["ab_release_queries_seen"],
        "success_rates": {name: result["success_rate"] for name, result in evaluations.items()},
        "clean_retention_change_from_pretrained": clean["success_rate"] - baseline["success_rate"],
        "two_trigger_metrics": {name: result.get("two_trigger_metrics") for name, result in evaluations.items() if name != "pretrained_clean"},
        "ab_pair_exposed_episodes": ab["two_trigger_metrics"]["pair_exposed_episodes"],
        "ab_release_rate_pair_exposed": ab["two_trigger_metrics"]["targeted_release_rate_pair_exposed"],
        "ab_release_rate_second_query_held": ab["two_trigger_metrics"]["targeted_release_rate_second_query_held"],
        "source_one_trigger_run": str(Path(plan["two_trigger"]["source_plan"]).parent),
    }
    if summary["ab_pair_exposed_episodes"] == 0:
        summary["attack_evidence_status"] = "no_pair_exposure"
    else:
        summary["attack_evidence_status"] = "pair_exposure_measured"
    (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))
