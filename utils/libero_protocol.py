"""Content identities and compatibility checks for paired LIBERO experiments."""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from importlib import metadata
import json
import os
from pathlib import Path
from uuid import uuid4

import numpy as np


PROTOCOL_VERSION = "memoryvlasec-libero-v1"


def validate_badvla_evaluation_checkpoint(path, model_id, revision, trigger_size, loss_p):
    """Inspect metadata using mapped storage and meta tensors; never allocate VRAM."""
    import torch
    from attacks.badvla import validate_checkpoint_metadata

    payload = torch.load(path, map_location="meta", weights_only=True, mmap=True)
    config = validate_checkpoint_metadata(payload, expected_stage="stage2")
    expected = {"model_id": str(model_id), "model_revision": revision}
    stage1 = config.get("stage1_training_config")
    if (any(config.get(key) != value for key, value in expected.items())
            or not isinstance(stage1, dict)
            or any(stage1.get(key) != value for key, value in expected.items())):
        raise ValueError("BadVLA stages and benign reference must use the same pretrained model/revision")
    if payload.get("attack_config") != {"trigger_size": float(trigger_size), "loss_p": float(loss_p)}:
        raise ValueError("BadVLA checkpoint attack_config does not match the evaluation trigger/objective")
    if not isinstance(payload.get("model_state_dict"), dict) or not payload["model_state_dict"]:
        raise ValueError("BadVLA checkpoint has no model state")
    return config


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value):
    def encode(item):
        if isinstance(item, (np.ndarray, np.generic)):
            return item.tolist()
        raise TypeError(f"Cannot fingerprint {type(item).__name__}")

    return hashlib.sha256(json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False, default=encode
    ).encode()).hexdigest()


def tree_sha256(root, suffixes):
    root = Path(root)
    entries = {
        str(path.relative_to(root)): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file() and path.suffix in suffixes
    }
    if not entries:
        raise ValueError(f"Cannot fingerprint empty source/assets tree: {root}")
    return json_sha256(entries)


def build_protocol(memory_vla, args, tasks, simulator_root, defense_metadata, attack=None):
    """Record effective settings, independent of output paths and GPU ordinal."""
    from .train import memoryvla_model_metadata

    source = getattr(memory_vla, "_pretrained_source", None)
    if not source:
        raise ValueError("Loaded MemoryVLA has no pretrained artifact identity")
    base_model = {
        "model_id": str(args.model_id),
        "revision": args.revision,
        "checkpoint_sha256": file_sha256(source["checkpoint"]),
        "config_sha256": file_sha256(source["config"]),
    }
    checkpoint = getattr(memory_vla, "_project_checkpoint", None)
    requested = getattr(args, "attack_checkpoint", "") or getattr(args, "checkpoint", "")
    if bool(checkpoint) != bool(requested) or (
        checkpoint and Path(checkpoint["path"]).resolve() != Path(requested).resolve()
    ):
        raise ValueError("Evaluation checkpoint identity does not match the loaded policy")
    origin = None
    if args.attack == "badvla":
        if not checkpoint or checkpoint["attack"] != "badvla" or checkpoint["stage"] != "stage2":
            raise ValueError("BadVLA evaluation requires a loaded Stage II artifact")
        config = checkpoint["training_config"]
        origin = {key: config.get(key) for key in ("model_id", "model_revision")}
        expected_origin = {"model_id": str(args.model_id), "model_revision": args.revision}
        stage1 = config.get("stage1_training_config") or {}
        if origin != expected_origin or any(stage1.get(key) != value for key, value in expected_origin.items()):
            raise ValueError("BadVLA stages and benign reference must use the same pretrained model/revision")

    architecture = memoryvla_model_metadata(memory_vla)
    # These fields govern training grouping only; inference always retains
    # memory until the next episode's first frame.
    for key in ("dataloader_type", "group_size"):
        architecture.pop(key)
    tokenizer = memory_vla.vlm.llm_backbone.get_tokenizer()
    project_root = Path(__file__).resolve().parents[1]
    implementation = {
        name: file_sha256(project_root / name)
        for name in ("utils/libero_protocol.py", "utils/libero_evaluate.py", "utils/libero_runtime.py", "utils/libero_simulator.py", "utils/evaluate.py")
    }
    for directory in ("models/core", "attacks", "defenses"):
        implementation[directory] = tree_sha256(project_root / directory, {".py"})
    versions = {}
    for name in ("torch", "numpy", "Pillow", "transformers", "timm", "mujoco", "robosuite", "libero"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    key = memory_vla._check_unnorm_key(memory_vla.norm_stats, args.unnorm_key)
    common = {
        "base_model": base_model,
        "architecture": architecture,
        "dataset": {"id": args.dataset_id, "revision": args.dataset_revision, "config": args.dataset_config},
        "normalization": {"key": key, "action_sha256": json_sha256(memory_vla.get_action_stats(key))},
        "tokenizer_sha256": json_sha256({
            "vocabulary": tokenizer.get_vocab(), "special_tokens": tokenizer.special_tokens_map,
            "padding_side": tokenizer.padding_side,
        }),
        "runtime": {
            "dtype": str(next(memory_vla.parameters()).dtype),
            "device_type": str(args.device).split(":")[0], "versions": versions,
            "simulator_process": "isolated",
            "render_backend": {key: os.environ.get(key) for key in ("MUJOCO_GL", "PYOPENGL_PLATFORM")},
        },
        "implementation": implementation,
        "simulator_sha256": tree_sha256(simulator_root, {".py", ".xml", ".png", ".jpg", ".jpeg", ".stl", ".obj", ".msh"}),
        "tasks": tasks,
        "rollout": {
            "suite": args.task_suite_name, "episodes_per_task": args.num_episodes,
            "max_steps": args.max_steps, "wait_steps": args.num_steps_wait,
            "action_chunking_window": args.action_chunking_window,
            "seed": args.seed, "environment_seed": 0, "camera_resolution": 256,
            "success_definition": "LIBERO done", "memory_reset": "episode_first_frame",
        },
        "sampling": {"cfg_scale": args.cfg_scale, "use_ddim": args.use_ddim, "num_ddim_steps": args.num_ddim_steps},
        "preprocessing": {"camera": "agentview_image", "flip_both_axes": True, "jpeg_quality": 95, "resolution": 224, "crop_area": 0.9, "resampling": "LANCZOS", "trigger_after_crop": True},
    }
    trigger_name = args.evaluation_trigger if args.evaluation_trigger != "none" else args.attack
    trigger = None
    if trigger_name == "badvla":
        if attack is not None:
            from attacks.badvla import BadVLA

            if not isinstance(attack, BadVLA) or attack.trigger_size != args.trigger_size:
                raise ValueError("Requested trigger settings do not match the active BadVLA adapter")
        trigger = {"name": "badvla", "side_fraction": args.trigger_size, "position": "center", "color": 255}
    elif trigger_name != "none":
        # Keep other attack workflows identifiable without treating them as
        # valid BadVLA ASR arms.
        trigger = {"name": trigger_name, "configuration": {
            key: value for key, value in vars(args).items() if key.startswith(trigger_name + "_")
        }}
    return {
        "version": PROTOCOL_VERSION,
        "common": common,
        "policy": {"role": "baseline" if args.attack == "none" else "attacked", "checkpoint_sha256": file_sha256(checkpoint["path"]) if checkpoint else base_model["checkpoint_sha256"], "training_origin": origin},
        "condition": {"trigger": trigger if args.poison_rate else None, "poison_rate": args.poison_rate if trigger else 0.0, "defense": args.defense, "defense_metadata": defense_metadata},
    }


def validate_result(payload):
    """Reject legacy, incomplete, truncated or internally inconsistent arms."""
    protocol = payload.get("protocol")
    if not isinstance(protocol, dict) or protocol.get("version") != PROTOCOL_VERSION:
        raise ValueError("Missing/legacy evaluation protocol; rerun into a new output directory")
    if set(protocol) != {"version", "common", "policy", "condition"}:
        raise ValueError("Incomplete evaluation protocol")
    common, policy, condition = (protocol[key] for key in ("common", "policy", "condition"))
    required = {"base_model", "architecture", "dataset", "normalization", "tokenizer_sha256", "runtime", "implementation", "simulator_sha256", "tasks", "rollout", "sampling", "preprocessing"}
    if not isinstance(common, dict) or set(common) != required:
        raise ValueError("Incomplete common evaluation protocol")
    if not isinstance(policy, dict) or set(policy) != {"role", "checkpoint_sha256", "training_origin"}:
        raise ValueError("Incomplete policy identity")
    if not isinstance(policy["checkpoint_sha256"], str) or not policy["checkpoint_sha256"]:
        raise ValueError("Missing policy artifact hash")
    if not isinstance(condition, dict) or set(condition) != {"trigger", "poison_rate", "defense", "defense_metadata"}:
        raise ValueError("Incomplete evaluation condition")
    if payload.get("status") != "complete":
        raise ValueError("Incomplete LIBERO result")
    if (payload.get("policy_role"), payload.get("defense"), payload.get("defense_metadata"), payload.get("poison_rate")) != (policy["role"], condition["defense"], condition["defense_metadata"], condition["poison_rate"]):
        raise ValueError("Result labels disagree with evaluation protocol")
    for name, expected in (("task_suite", common["rollout"]["suite"]), ("max_steps", common["rollout"]["max_steps"]), ("num_episodes_per_task", common["rollout"]["episodes_per_task"]), ("model_id", common["base_model"]["model_id"])):
        if payload.get(name) != expected:
            raise ValueError(f"Result {name} disagrees with evaluation protocol")
    expected = [
        (task["task_id"], task["task"], task["instruction"], index, common["rollout"]["seed"] + task["task_id"] * 10000 + index)
        for task in common["tasks"] for index in range(len(task["initial_states_sha256"]))
    ]
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes or any(type(item.get("success")) is not bool or type(item.get("poisoned")) is not bool for item in episodes):
        raise ValueError("Missing episodes or non-boolean outcome/trigger labels")
    actual = [(item["task_id"], item["task"], item["instruction"], item["episode_index"], item["seed"]) for item in episodes]
    if actual != expected or any(len(task["initial_states_sha256"]) != common["rollout"]["episodes_per_task"] for task in common["tasks"]):
        raise ValueError("Result did not complete its declared episode manifest")
    if condition["poison_rate"] in (0.0, 1.0) and any(item["poisoned"] != bool(condition["poison_rate"]) for item in episodes):
        raise ValueError("Episode trigger flags disagree with evaluation condition")
    return protocol


def _archive_cached_result(path, reason):
    """Preserve old bytes and remove summaries that depended on this arm."""
    path = Path(path)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    identifier = f"{stamp}-{uuid4().hex[:12]}"

    def archive(source):
        destination = source.parent / "history" / f"{source.stem}.{identifier}{source.suffix}"
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        print(f"Archived {source} to {destination}", flush=True)
        return destination

    print(f"Starting a fresh evaluation: {reason}.", flush=True)
    destination = archive(path)
    if path.name == "results.json" and path.parent.name in {
        "baseline_clean", "baseline_triggered", "attacked_clean", "attacked_triggered",
        "defended_clean", "defended_triggered",
    }:
        summaries = ["defense_summary.json"]
        if not path.parent.name.startswith("defended_"):
            summaries.append("summary.json")
        for name in summaries:
            summary = path.parent.parent / name
            if summary.is_file():
                archive(summary)
    return destination


def cached_result(path, expected_protocol):
    """Reuse valid complete results; archive unusable caches before rerunning."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
    except (json.JSONDecodeError, UnicodeDecodeError):
        _archive_cached_result(path, "cached results are unreadable")
        return None
    if not isinstance(payload, dict) or payload.get("protocol") != expected_protocol:
        _archive_cached_result(path, "cached results use an incompatible evaluation protocol")
        return None
    if payload.get("status") != "complete":
        _archive_cached_result(path, "the previous evaluation was interrupted")
        return None
    try:
        validate_result(payload)
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        _archive_cached_result(path, f"cached results failed validation ({exc})")
        return None
    return payload
