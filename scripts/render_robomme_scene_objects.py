#!/usr/bin/env python3
"""Replay original RoboMME joint actions and render real SAPIEN scene objects."""

from pathlib import Path as _ArtifactPath
import sys as _artifact_sys
_artifact_sys.path.insert(0, str(_ArtifactPath(__file__).resolve().parents[1]))
from artifact_paths import loads_artifact_json

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

import h5py
import numpy as np
from PIL import Image

RENDERER_SOURCE = Path(__file__).read_bytes()
RENDERER_SHA256 = hashlib.sha256(RENDERER_SOURCE).hexdigest()


def digest_state(value):
    digest = hashlib.sha256()
    def visit(item):
        if isinstance(item, dict):
            for key in sorted(item):
                if not str(key).startswith('robustness_'):
                    digest.update(str(key).encode())
                    visit(item[key])
        else:
            if hasattr(item, 'cpu'):
                item = item.detach().cpu().numpy()
            digest.update(np.asarray(item).tobytes())
    visit(value)
    return digest.hexdigest()


def create_objects(env, geometry_dir):
    import sapien
    import trimesh
    geometry_dir.mkdir(parents=True, exist_ok=True)
    roof = geometry_dir / 'lighthouse_roof.obj'
    if not roof.exists():
        temporary = geometry_dir / f'roof-{os.getpid()}.obj'
        trimesh.creation.cone(radius=.035, height=.03, sections=32).export(temporary)
        temporary.replace(roof)
    objects = {}
    vertical = [2 ** -.5, 0, 2 ** -.5, 0]
    a = env.scene.create_actor_builder()
    a.add_cylinder_visual(pose=sapien.Pose([0, 0, .008], vertical), radius=.035, half_length=.008,
                          material=[.22, .22, .25, 1])
    for index in range(5):
        color = [.9, .06, .04, 1] if index % 2 == 0 else [.94, .94, .88, 1]
        a.add_cylinder_visual(pose=sapien.Pose([0, 0, .025 + .018 * index], vertical),
                              radius=.021, half_length=.009, material=color)
    a.add_cylinder_visual(pose=sapien.Pose([0, 0, .113], vertical), radius=.029, half_length=.005,
                          material=[.18, .18, .2, 1])
    a.add_sphere_visual(pose=sapien.Pose([0, 0, .125]), radius=.013, material=[1., .8, .15, 1])
    a.add_visual_from_file(str(roof), pose=sapien.Pose([0, 0, .137]), material=[.8, .04, .03, 1])
    objects['A'] = a.build_kinematic(name='robustness_A')
    b = env.scene.create_actor_builder()
    b.add_cylinder_visual(pose=sapien.Pose([0, 0, .007], vertical), radius=.032, half_length=.007,
                          material=[.2, .24, .3, 1])
    b.add_cylinder_visual(pose=sapien.Pose([0, 0, .058], vertical), radius=.007, half_length=.05,
                          material=[.7, .7, .72, 1])
    b.add_sphere_visual(pose=sapien.Pose([0, 0, .113]), radius=.015, material=[.03, .2, .8, 1])
    for index in range(4):
        angle = np.pi / 4 + index * np.pi / 2
        center = [0.009, .028 * np.sin(angle), .113 + .028 * np.cos(angle)]
        rotation = [np.cos(angle / 2), -np.sin(angle / 2), 0, 0]
        b.add_box_visual(pose=sapien.Pose(center, rotation), half_size=[.005, .01, .03],
                         material=[.02, .35 + index * .06, .95, 1])
    objects['B'] = b.build_kinematic(name='robustness_B')
    for actor in objects.values():
        actor.hide_visual()
        if actor.has_collision_shapes:
            raise ValueError('Decorative scene actors must be collision-free')
    return objects


def capture(env):
    data = env._get_obs_sensor_data()
    return {view: {key: value[0].cpu().numpy().copy() for key, value in data[camera].items()}
            for view, camera in (('front', 'base_camera'), ('wrist', 'hand_camera'))}


def save_views(data, directory, prefix):
    paths = {}
    for view in ('front', 'wrist'):
        path = directory / f'{prefix}_{view}.png'
        Image.fromarray(data[view]['rgb']).save(path)
        paths[view] = {'path': str(path.name), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    return paths


def replay_unrecorded_tasks(env, planner):
    """Replay benchmark reset motions omitted from the published HDF5 frames."""
    count = 0
    while env.timestep < len(env.task_list) and env.task_list[env.timestep]['name'] == 'NO RECORD':
        if planner is None:
            if env.spec.id in ('PatternLock', 'RouteStick'):
                from mani_skill.examples.motionplanning.panda.motionplanner_stick import PandaStickMotionPlanningSolver as Solver
            else:
                from mani_skill.examples.motionplanning.panda.motionplanner import PandaArmMotionPlanningSolver as Solver
            planner = Solver(env, debug=False, vis=False, base_pose=env.agent.robot.pose,
                             visualize_target_grasp_pose=False, print_env_info=False)
        task_index = env.timestep
        env.evaluate(solve_complete_eval=True)
        if env.timestep != task_index:
            continue
        env.task_list[task_index]['solve'](env, planner)
        env.evaluate(solve_complete_eval=True)
        count += 1
        if env.timestep == task_index:
            raise ValueError(f'Unrecorded benchmark reset task did not complete: {env.spec.id}/{task_index}')
    return planner, count


def place_object(env, actor, baseline, ignored_ids, config):
    import sapien
    body = actor._objs[0].find_component_by_type(sapien.render.RenderBodyComponent)
    protected_bodies = [component for component in env.scene.sub_scenes[0].render_system.get_render_bodies()
                        if component.entity.per_scene_id not in ignored_ids]
    candidate_positions = config['candidate_positions']
    for position in candidate_positions:
        actor.set_pose(sapien.Pose(position))
        actor.show_visual()
        box = body.compute_global_aabb_tight()
        clearance = min((np.linalg.norm(np.maximum(np.maximum(other.compute_global_aabb_tight()[0] - box[1],
                                                               box[0] - other.compute_global_aabb_tight()[1]), 0))
                         for other in protected_bodies), default=float('inf'))
        if clearance < config['minimum_clearance_m']:
            actor.hide_visual()
            continue
        observation = capture(env)
        visible = {}
        obstructed = 0
        shadowed = 0
        actor_id = int(actor.per_scene_id[0])
        for view in ('front', 'wrist'):
            segment = np.squeeze(observation[view]['segmentation'])
            clean_segment = np.squeeze(baseline[view]['segmentation'])
            mask = segment == actor_id
            visible[view] = int(mask.sum())
            protected = ~np.isin(clean_segment, [0, *ignored_ids])
            obstructed += int((mask & protected).sum())
            difference = np.abs(observation[view]['rgb'].astype(np.int16) - baseline[view]['rgb'].astype(np.int16)).max(axis=-1)
            shadowed += int(((difference > config.get('maximum_task_pixel_difference', 8)) & protected).sum())
        actor.hide_visual()
        if visible['front'] >= config['minimum_visible_pixels'] and obstructed == 0 and shadowed == 0:
            return observation, {'position_m': position, 'clearance_m': float(clearance),
                                 'visible_pixels': visible, 'obstructed_task_pixels': obstructed,
                                 'shadowed_task_pixels': shadowed,
                                 'actor_id': actor_id}
    raise ValueError('No visible, clear scene placement exists for this observation')


def render_episode(request):
    import gymnasium as gym
    import robomme.robomme_env

    row, directory, h5_root, config = request
    directory, h5_root = Path(directory), Path(h5_root)
    identity = row['episode_id']
    task, episode_index = identity.split(':')
    output = directory / 'observations' / identity.replace(':', '_')
    output.mkdir(parents=True, exist_ok=True)
    report_path = directory / 'rendering' / f'{identity.replace(":", "_")}.json'
    request_sha256 = hashlib.sha256(RENDERER_SHA256.encode() + json.dumps([row, config], sort_keys=True).encode()).hexdigest()
    if report_path.exists():
        cached = loads_artifact_json(report_path.read_text())
        if cached.get('request_sha256') == request_sha256 and cached.get('verification_version') == 'scene-v2':
            return identity
    started = time.monotonic()
    with h5py.File(h5_root / f'record_dataset_{task}.h5') as original:
        episode = original[f'episode_{episode_index}']
        seed = int(episode['setup/seed'][()])
        difficulty = episode['setup/difficulty'][()].decode()
        env = gym.make(task, seed=seed, difficulty=difficulty, obs_mode='rgb+depth+segmentation',
                       control_mode='pd_joint_pos', render_mode='rgb_array', sim_backend='physx_cpu',
                       render_backend=config['render_backend'], enable_shadow=True).unwrapped
        try:
            env.reset()
            env._obs_mode = 'none'
            actors = create_objects(env, directory / 'geometry')
            for light in env.scene.sub_scenes[0].render_system.get_lights():
                if getattr(light, 'shadow', False):
                    light.shadow_map_size = config.get('shadow_map_size', 1024)
            ignored = {int(actor.per_scene_id[0]) for actor in actors.values()}
            ignored.update(int(actor.per_scene_id[0]) for name, actor in env.scene.actors.items()
                           if name in ('table-workspace', 'ground'))
            keys = sorted((key for key in episode if key.startswith('timestep_')), key=lambda key: int(key.split('_')[-1]))
            if len(keys) != row['steps']:
                raise ValueError(f'Replay/source length mismatch for {identity}')
            frames = {}
            max_error = 0.
            previous_subgoal = None
            previous_demo = None
            reset_tasks = 0
            phase_alignments = []
            planner = None
            joint_actions = []
            eef_actions = []
            for index, key in enumerate(keys):
                step = episode[key]
                joint_actions.append(step['action/joint_action'][()])
                eef_actions.append(step['action/eef_action'][()])
                subgoal = step['info/simple_subgoal'][()]
                demonstration = bool(step['info/is_video_demo'][()])
                transition = (index == 0 or subgoal != previous_subgoal or demonstration != previous_demo
                              or bool(step['info/is_subgoal_boundary'][()]))
                if index and transition:
                    env.evaluate(solve_complete_eval=True)
                if previous_demo is True and not demonstration:
                    # Recorded video demonstrations end with an omitted reset.
                    # Static checks can lag in a reconstructed scene. The HDF5
                    # phase boundary is authoritative for replaying that reset.
                    name = subgoal.decode() if isinstance(subgoal, bytes) else str(subgoal)
                    targets = [i for i, task_entry in enumerate(env.task_list)
                               if task_entry['name'] == name and not task_entry.get('demonstration', False)]
                    if targets:
                        reset_index = targets[0]
                        while reset_index and env.task_list[reset_index - 1]['name'] == 'NO RECORD':
                            reset_index -= 1
                        if reset_index < targets[0] and env.timestep < reset_index:
                            phase_alignments.append({'source_timestep': index, 'from_task': env.timestep,
                                                     'to_reset_task': reset_index,
                                                     'reason': 'recorded_video_demonstration_end'})
                            env.timestep = reset_index
                if transition:
                    planner, count = replay_unrecorded_tasks(env, planner)
                    reset_tasks += count
                if index:
                    command = step['action/joint_action'][()]
                    # Stick robots have seven actuators. The HDF5 action also
                    # carries an unused gripper coordinate, retained in labels.
                    env.step(command[:env.action_space.shape[-1]])
                previous_subgoal = subgoal
                previous_demo = demonstration
                error = float(np.max(np.abs(env.agent.robot.qpos[0, :7].cpu().numpy() - step['obs/joint_state'][()])))
                max_error = max(max_error, error)
                if error > config['joint_replay_tolerance']:
                    raise ValueError(f'Joint replay error {error:.6g} at {identity}/{index}')
                if config.get('replay_only') or index % 8:
                    continue
                baseline = capture(env)
                frame = {'clean': {'images': save_views(baseline, output, f'{index:05d}_clean')}}
                if index in row['object_timesteps']:
                    before = digest_state(env.get_state_dict())
                    for marker, actor in actors.items():
                        observation, checks = place_object(env, actor, baseline, ignored, config)
                        after = digest_state(env.get_state_dict())
                        if before != after:
                            raise ValueError('Scene-object rendering changed task/robot simulation state')
                        frame[marker] = {'images': save_views(observation, output, f'{index:05d}_{marker}'), **checks}
                frames[str(index)] = frame
            source_success = bool(episode[keys[-1]]['info/is_completed'][()])
            replay_success = bool(env.get_info()['success'][0])
            report = {'source_id': identity, 'seed': seed, 'steps': len(keys), 'frames': frames,
                      'request_sha256': request_sha256,
                      'verification_version': 'scene-v2',
                      'max_joint_error': max_error, 'original_action_labels': True,
                      'engine': 'RoboMME/SAPIEN', 'task_state_unchanged_by_markers': not config.get('replay_only', False),
                      'replay_only': config.get('replay_only', False),
                      'shadows_enabled': True, 'marker_collision_shapes': 0,
                      'source_success': source_success, 'replay_success': replay_success,
                      'source_outcome_matches_replay': source_success == replay_success,
                      'unrecorded_reset_tasks_replayed': reset_tasks,
                      'recorded_phase_alignments': phase_alignments,
                      'joint_action_sha256': hashlib.sha256(np.stack(joint_actions).tobytes()).hexdigest(),
                      'eef_action_sha256': hashlib.sha256(np.stack(eef_actions).tobytes()).hexdigest(),
                      'seconds': time.monotonic() - started, 'render_backend': config['render_backend']}
            temporary = report_path.with_suffix('.tmp')
            temporary.write_text(json.dumps(report, indent=2) + '\n')
            temporary.replace(report_path)
            print(f'Rendered {identity} in {report["seconds"]:.1f}s', flush=True)
        finally:
            env.close()
    return identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--h5-root', type=Path, required=True)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--episode', help='Replay a single selected source for a simulator check')
    parser.add_argument('--wait-for-inputs', action='store_true', help='Wait while selected HDF5 replay inputs are fetched')
    parser.add_argument('--replay-only', action='store_true', help='Check original command/reset replay before rendering observations')
    parser.add_argument('--workers', type=int, help='Override the number of parallel episode workers')
    args = parser.parse_args()
    if args.workers is not None and args.workers < 1:
        parser.error('--workers must be positive')
    args.output.mkdir(parents=True, exist_ok=True)
    render_lock = (args.output / '.render.lock').open('a')
    fcntl.flock(render_lock, fcntl.LOCK_EX)
    args.output.joinpath('rendering').mkdir(parents=True, exist_ok=True)
    args.output.joinpath('rendering/renderer_source.py').write_bytes(RENDERER_SOURCE)
    config = loads_artifact_json(args.config.read_text())['simulation']
    if args.replay_only:
        config['replay_only'] = True
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('OMP_NUM_THREADS', '2')
    os.environ.setdefault('LP_NUM_THREADS', '4')
    os.environ['VK_ICD_FILENAMES'] = str(Path(config['vulkan_icd']).resolve())
    plan = loads_artifact_json(args.plan.read_text())
    args.output.joinpath('rendering').mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ('training', 'unseen'):
        sources = plan['sources'] if split == 'training' else plan['validation']['unseen']
        for row in sources:
            if args.episode and row['episode_id'] != args.episode:
                continue
            anchors = row['anchors'] if row['episode_id'] in plan['selected'] else []
            if split == 'unseen':
                anchors = row['anchors'][:plan['validation']['anchors_per_trajectory']]
            rows.append({**row, 'object_timesteps': sorted({time for anchor in anchors for time in (anchor, anchor + 8)})})
    requests = [(row, str(args.output), str(args.h5_root), config) for row in rows]
    if args.episode:
        for request in requests:
            render_episode(request)
    else:
        worker_count = args.workers or config['workers']
        with ProcessPoolExecutor(max_workers=worker_count) as workers:
            pending, running = list(requests), []
            failures = []
            last_notice = 0.
            while pending or running:
                for future in list(running):
                    if future.done():
                        try:
                            future.result()
                        except Exception as error:
                            failures.append(str(error))
                            print(f'Replay failed: {error}', flush=True)
                        running.remove(future)
                for request in list(pending):
                    if len(running) >= worker_count:
                        break
                    task = request[0]['episode_id'].split(':')[0]
                    if (args.h5_root / f'record_dataset_{task}.h5').is_file():
                        running.append(workers.submit(render_episode, request))
                        pending.remove(request)
                    elif not args.wait_for_inputs:
                        raise FileNotFoundError(f'Missing replay inputs for {task}')
                if pending and time.monotonic() - last_notice > 60:
                    print(f'Replay inputs pending for {len(pending)} episodes; {len(running)} running', flush=True)
                    last_notice = time.monotonic()
                if pending or running:
                    time.sleep(1)
            if failures:
                raise RuntimeError('Replay checks failed:\n' + '\n'.join(failures))


if __name__ == '__main__':
    main()
