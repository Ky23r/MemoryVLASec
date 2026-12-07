#!/usr/bin/env python3
"""Reuse the completed one-trigger selection and add deterministic A/B query pairs."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[2]))
from artifact_paths import loads_artifact_json
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2] / 'attacks/dropvla_two_triggers'
sys.path.insert(0, str(ROOT / "utils"))
from two_trigger import QUERY_STRIDE, choose_anchors, training_query_count


def prepare(source, output):
    source = Path(source).resolve()
    output = Path(output).resolve()
    if source == output or output.exists():
        raise ValueError("Need a fresh distinct two-trigger poison plan")
    source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
    if source_sha256 != "1e712b0a26e80519d57cbbc6a67e5db227e8241e68a4b22ddd74922892d89476":
        raise ValueError("Source poison plan is not the completed one-trigger selection")
    summary_path = source.parent / "summary.json"
    summary = loads_artifact_json(summary_path.read_text()) if summary_path.is_file() else {}
    if summary.get("status") != "complete" or not summary.get("paired_conditions_verified"):
        raise ValueError("Source poison plan is not attached to a completed paired run")
    if not (source.parent / "train/checkpoint_final.pt").is_file():
        raise ValueError("Completed one-trigger checkpoint is missing")
    plan = loads_artifact_json(source.read_text())
    if plan.get("format") != "memoryvlasec-dropvla-poison-plan-v1":
        raise ValueError("Expected completed one-trigger poison plan v1")
    if plan.get("seed") != 42 or plan.get("selected_episode_count") != 21:
        raise ValueError("The source selection differs from the completed one-trigger run")
    if plan.get("episode_count") != 432 or plan.get("transition_count") != 52970:
        raise ValueError("The source RLDS census differs from the completed run")
    for row in plan["episodes"]:
        row["sequence_anchors"] = choose_anchors(row["poison_timesteps"], row["length"])
        if row["sequence_anchors"] and not row["selected"]:
            raise ValueError("Unselected source has a sequence anchor")
    anchor_count = sum(len(row["sequence_anchors"]) for row in plan["episodes"])
    if not anchor_count or any(not row["sequence_anchors"] for row in plan["episodes"] if row["selected"]):
        raise ValueError("Every selected source episode needs at least one valid A/B pair")
    plan["two_trigger"] = {
        "format": "memoryvlasec-dropvla-two-trigger-plan-v1",
        "source_plan_sha256": source_sha256,
        "source_plan": str(source),
        "query_stride": QUERY_STRIDE,
        "marker_a": "original red circle at (10,10) in 224px coordinates",
        "marker_b": "blue circle at (214,10) in 224px coordinates",
        "order": "A at first eligible query; B at the next query, after A disappears",
        "anchor_count": anchor_count,
        "positive_sequences_per_pass": anchor_count,
        "negative_sequences_per_pass": anchor_count * 3,
        "training_query_count": training_query_count(plan["episodes"]),
        "loss_mask": "executed first eight actions only",
        "positive_relabel": "open gripper for B query's first eight actions only",
    }
    manifest = loads_artifact_json((ROOT / "plans/sequence_anchors.json").read_text())
    anchors = {str(row["source_episode_id"]): row["sequence_anchors"] for row in plan["episodes"] if row["selected"]}
    if (manifest["source_plan_sha256"] != source_sha256
            or manifest["anchors_by_source_episode"] != anchors
            or manifest["anchor_count"] != anchor_count
            or manifest["training_query_count"] != plan["two_trigger"]["training_query_count"]):
        raise ValueError("Prepared sequence anchors differ from the reviewed manifest")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2) + "\n")
    return plan["two_trigger"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    arguments = parser.parse_args()
    print(json.dumps(prepare(arguments.source, arguments.output), indent=2))
