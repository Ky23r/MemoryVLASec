"""Validate LIBERO dependencies and simulator assets before loading a policy."""

from importlib import metadata
from ctypes.util import find_library
import os
from pathlib import Path

import numpy as np
import torch

from .libero_simulator import IsolatedLiberoEnv


def _release_render_buffers(env):
    """Release buffers and EGL context before a renderer can become garbage.

    robosuite's renderer retains its simulator, delaying its destructor. Its
    EGL destructor calls eglReleaseThread, which can unbind a newer renderer
    if garbage collection runs during policy inference. Free both resources
    now; upstream's later destructors then have no live context to release.
    """
    simulator = getattr(getattr(env, "env", env), "sim", None)
    renderer = getattr(simulator, "_render_context_offscreen", None)
    if renderer is not None and not getattr(renderer, "_memoryvlasec_released", False):
        renderer.gl_ctx.make_current()
        try:
            renderer.con.free()
        finally:
            renderer.gl_ctx.free()
            renderer._memoryvlasec_released = True


def step_libero_env(env, action):
    """Restore the renderer context after inference before reading pixels."""
    simulator = getattr(getattr(env, "env", env), "sim", None)
    renderer = getattr(simulator, "_render_context_offscreen", None)
    if renderer is not None:
        renderer.gl_ctx.make_current()
    return env.step(action)


def reset_libero_env(env):
    if getattr(getattr(env, "env", env), "hard_reset", False):
        _release_render_buffers(env)
    return env.reset()


def close_libero_env(env):
    try:
        _release_render_buffers(env)
    finally:
        env.close()


def load_libero_cases(args):
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    try:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
    except Exception as exc:
        raise RuntimeError(
            f"LIBERO is not importable ({type(exc).__name__}: {exc}). "
            "Install requirements.txt and run bash scripts/download_assets.sh."
        ) from exc

    suite = benchmark.get_benchmark_dict()[args.task_suite_name]()
    requested = getattr(args, "task_ids", None)
    if requested is not None and (not requested or len(set(requested)) != len(requested)
                                   or any(i < 0 or i >= suite.n_tasks for i in requested)):
        raise ValueError("--task_ids must be distinct valid indices for the selected LIBERO suite")
    cases = []
    for task_id in range(suite.n_tasks):
        if requested is not None and task_id not in requested:
            continue
        task = suite.get_task(task_id)
        # LIBERO stores float64 NumPy arrays, rather than tensor weights.
        with torch.serialization.safe_globals([
            np.core.multiarray._reconstruct, np.ndarray, np.dtype,
            type(np.dtype(np.float64)),
        ]):
            states = suite.get_task_init_states(task_id)
        states = np.asarray(states)
        if states.ndim != 2 or not len(states) or not np.isfinite(states).all():
            raise ValueError(f"Task {task_id} has invalid LIBERO initial states")
        if args.num_episodes > len(states):
            raise ValueError(f"Task {task_id} has only {len(states)} initial states")
        bddl_file = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        if not bddl_file.is_file():
            raise FileNotFoundError(f"LIBERO task file is missing: {bddl_file}")
        cases.append((task_id, task, states, str(bddl_file)))
    if not cases:
        raise ValueError(f"LIBERO suite {args.task_suite_name} contains no tasks")
    return cases, IsolatedLiberoEnv, get_libero_path


def preflight_libero(args):
    """Exercise the simulator without allocating the multi-billion parameter policy."""
    if os.environ.get("MUJOCO_GL", "osmesa") == "osmesa" and not find_library("OSMesa"):
        raise RuntimeError("OSMesa rendering requires libosmesa6. Install the project requirements (and libosmesa6 for OSMesa).")
    for package, expected in (("mujoco", "2.3.7"), ("robosuite", "1.4.0")):
        try:
            installed = metadata.version(package)
        except metadata.PackageNotFoundError:
            installed = "missing"
        if installed != expected:
            raise RuntimeError(
                f"LIBERO requires {package}=={expected}; found {installed}. "
                "Install the project requirements (and libosmesa6 for OSMesa)."
            )
    config_dir = Path(os.environ.get("LIBERO_CONFIG_PATH", str(Path.home() / ".libero")))
    if not (config_dir / "config.yaml").is_file():
        # Upstream LIBERO prompts for interactive setup during import.
        raise FileNotFoundError(
            f"LIBERO config is missing: {config_dir / 'config.yaml'}. "
            "Run bash scripts/download_assets.sh and use the workflow scripts "
            "or export LIBERO_CONFIG_PATH to the generated config directory."
        )
    cases, environment_class, _ = load_libero_cases(args)
    print("Checking LIBERO simulator before loading the policy...", flush=True)
    env = None
    try:
        _, _, states, bddl_file = cases[0]
        env = environment_class(
            bddl_file_name=bddl_file, camera_heights=256, camera_widths=256,
        )
        env.seed(0)
        reset_libero_env(env)
        env.set_init_state(states[0])
        observation, _, _, _ = step_libero_env(env, [0, 0, 0, 0, 0, 0, -1])
        image = np.asarray(observation["agentview_image"])
        if image.shape != (256, 256, 3):
            raise ValueError(f"Unexpected LIBERO camera shape: {image.shape}")
    except Exception as exc:
        raise RuntimeError(
            f"LIBERO simulator preflight failed ({type(exc).__name__}: {exc})"
        ) from exc
    finally:
        if env is not None:
            close_libero_env(env)
    print(f"LIBERO preflight passed: {len(cases)} tasks and simulator rendering.", flush=True)
