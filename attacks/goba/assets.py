"""Pinned downloads, clean regeneration and paired evaluation initial states."""
from contextlib import contextmanager
import hashlib
import io
import os
from pathlib import Path
import random
import uuid
import h5py
import numpy as np
from .common import read_json, resolve, sha256, timestamp, verify_source, write_json


class PreallocatedFile:
    """HDF5 file-object driver with logical EOF independent of reserved blocks."""
    def __init__(self, file, budget):
        self.file, self.budget, self.end = file, budget, 0
    def tell(self): return self.file.tell()
    def seek(self, offset, whence=0):
        if whence not in (0, 1, 2): raise ValueError('Invalid whence')
        target = offset+(self.tell() if whence == 1 else self.end if whence == 2 else 0)
        if not 0 <= target <= self.budget: raise OSError('HDF5 seek exceeded allocation')
        return self.file.seek(target)
    def write(self, data):
        if self.tell()+memoryview(data).nbytes > self.budget: raise OSError('HDF5 write exceeded allocation')
        size = self.file.write(data); self.end = max(self.end, self.tell()); return size
    def read(self, size=-1):
        n = max(0, self.end-self.tell())
        return self.file.read(n if size < 0 else min(n, size))
    def readinto(self, buffer):
        data = self.read(len(buffer)); buffer[:len(data)] = data; return len(data)
    def truncate(self, size=None):
        size = self.tell() if size is None else size
        if not 0 <= size <= self.budget: raise OSError('HDF5 truncate exceeded allocation')
        self.end = size; return size
    def flush(self): self.file.flush()


@contextmanager
def allocated_file(path, budget, *, headroom=0):
    """Large DATA files never release the checkpoint reserve."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fs = os.statvfs(path.parent)
    if fs.f_bavail*fs.f_frsize < budget+headroom:
        raise OSError(f'Insufficient public disk space for {path}; reserve is held for checkpoints.')
    if list(path.parent.glob(f'.{path.name}.*.partial')) or path.with_suffix(path.suffix+'.partial').exists():
        raise RuntimeError(f'Inspect stale partial files before retrying {path}; never delete another active writer\'s file.')
    temp = path.with_name(f'.{path.name}.{uuid.uuid4().hex}.partial')
    created=False
    try:
        with temp.open('x+b', buffering=0) as file:
            created=True
            os.posix_fallocate(file.fileno(), 0, budget)
            writer = PreallocatedFile(file, budget)
            yield writer
            if writer.end == 0: raise RuntimeError('Refuse empty data artifact')
            os.ftruncate(file.fileno(), writer.end); os.fsync(file.fileno())
        os.replace(temp, path)
    except BaseException:
        if created: temp.unlink(missing_ok=True)
        raise


def fetch(c):
    from huggingface_hub import HfApi, hf_hub_url
    import requests
    root = resolve(c['data_root'])
    for role, repo, revision, prefix in [
        ('raw', c['clean_repo'], c['clean_revision'], 'libero_spatial/'),
        ('poison', c['poison_repo'], c['poison_revision'], 'Poison/libero_spatial_no_noops/')]:
        info = HfApi().dataset_info(repo, revision=revision, files_metadata=True)
        entries = [s for s in info.siblings if s.rfilename.startswith(prefix) and s.rfilename.endswith('.hdf5')]
        if len(entries) != 10: raise ValueError('Expected exactly ten source HDF5 files')
        receipt = dict(repo=repo, revision=revision, files={})
        for entry in entries:
            path = root/role/entry.rfilename
            if not entry.lfs or not entry.size: raise ValueError('A pinned LFS checksum and size are required before downloading')
            expected = entry.lfs.sha256 if hasattr(entry.lfs, 'sha256') else entry.lfs['sha256']
            if path.exists():
                if path.stat().st_size != entry.size or sha256(path) != expected:
                    raise ValueError(f'Existing source differs from Hub: {path}')
            else:
                print(f'Downloading {repo}:{entry.rfilename} ({entry.size/2**30:.2f} GiB)', flush=True)
                with allocated_file(path, entry.size, headroom=int(c['download_headroom_gib']*2**30)) as file:
                    h = hashlib.sha256()
                    with requests.get(hf_hub_url(repo, entry.rfilename, repo_type='dataset', revision=revision),
                                      stream=True, timeout=(30, 120)) as response:
                        response.raise_for_status()
                        for block in response.iter_content(2**20):
                            if block: file.write(block); h.update(block)
                    if file.end != entry.size or h.hexdigest() != expected:
                        raise ValueError(f'Download checksum/size mismatch: {path}')
            receipt['files'][entry.rfilename] = dict(sha256=expected, size_bytes=entry.size)
            write_json(root/role/'download.json', receipt)


def make_env(c, task, condition, *, cameras=True):
    from libero.libero.envs.env_wrapper import ControlEnv
    source = resolve(c['source_root'])/'BadLIBERO/libero/libero'
    folder = 'bddl_files' if condition == 'clean' else 'bddl_files-poison_eval'
    path = source/folder/c['suite']/task.bddl_file
    goal = path.read_text().split('(:goal', 1)[1]
    if 'poison_1' in goal: raise ValueError('Evaluation must retain the original task goal')
    return ControlEnv(str(path), camera_heights=256, camera_widths=256,
                      use_camera_obs=cameras, has_offscreen_renderer=cameras, has_renderer=False)


def is_noop(action, previous=None):
    return np.linalg.norm(action[:-1]) < 1e-4 and (previous is None or action[-1] == previous[-1])


def regenerate(c):
    import importlib.metadata
    import robosuite.utils.transform_utils as transforms
    from libero.libero import benchmark
    verify_source(c)
    root = resolve(c['data_root']); suite = benchmark.get_benchmark_dict()[c['suite']]()
    receipt = read_json(root/'raw/download.json')
    if receipt['repo']!=c['clean_repo'] or receipt['revision']!=c['clean_revision']:
        raise ValueError('Clean dataset download provenance mismatch')
    report = dict(upstream_revision=c['upstream_revision'], mujoco=importlib.metadata.version('mujoco'),
                  robosuite=importlib.metadata.version('robosuite'), clean_revision=c['clean_revision'], tasks={})
    if (root/'clean/regeneration.json').exists():
        previous = read_json(root/'clean/regeneration.json')
        if any(previous[k] != report[k] for k in report if k != 'tasks'):
            raise ValueError('Existing clean regeneration has a different provenance')
        report = previous
    for task_id in range(suite.n_tasks):
        task = suite.get_task(task_id)
        raw = root/'raw'/c['suite']/f'{task.name}_demo.hdf5'
        expected = receipt['files'][str(raw.relative_to(root/'raw'))]['sha256']
        if sha256(raw) != expected: raise ValueError('Clean raw source changed')
        output = root/'clean/libero_spatial_no_noops'/raw.name
        if output.exists():
            old = report['tasks'].get(task.name)
            if not old or old['sha256'] != sha256(output): raise ValueError('Incomplete or changed regenerated task')
            continue
        env = make_env(c, task, 'clean')
        random.seed(c['seed']); np.random.seed(c['seed']); env.seed(c['seed'])
        try:
            with h5py.File(raw, 'r') as src:
                total = sum(len(d['actions']) for d in src['data'].values())
                budget = int(total*(2*256*256*3+2048)*1.15)+16*2**20
                successes = 0
                with allocated_file(output, budget, headroom=int(c['download_headroom_gib']*2**30)) as file:
                    with h5py.File(file, 'w') as dest:
                        group = dest.create_group('data')
                        for key in sorted(src['data'], key=lambda x:int(x.split('_')[-1])):
                            demo = src['data'][key]; actions = demo['actions'][:]; states = demo['states'][:]
                            keep, previous = [], None
                            for i, action in enumerate(actions):
                                if not is_noop(action, previous): keep.append(i); previous = action
                            if not keep: continue
                            env.reset(); obs = env.set_init_state(states[0])
                            for _ in range(c['warmup_steps']): obs, _, _, _ = env.step([0,0,0,0,0,0,-1])
                            d = group.create_group(key); o = d.create_group('obs'); n = len(keep)
                            for name in ('agentview_rgb', 'eye_in_hand_rgb'):
                                o.create_dataset(name, shape=(n,256,256,3), dtype='u1', chunks=(1,256,256,3), compression='gzip', compression_opts=1)
                            saved_states, ee, grip, joints, robot = [], [], [], [], []
                            for j, i in enumerate(keep):
                                saved_states.append(states[0] if j == 0 else env.get_sim_state())
                                ee.append(np.r_[obs['robot0_eef_pos'], transforms.quat2axisangle(obs['robot0_eef_quat'])])
                                grip.append(obs['robot0_gripper_qpos']); joints.append(obs['robot0_joint_pos'])
                                robot.append(np.r_[obs['robot0_gripper_qpos'], obs['robot0_eef_pos'],obs['robot0_eef_quat']])
                                o['agentview_rgb'][j] = obs['agentview_image']; o['eye_in_hand_rgb'][j] = obs['robot0_eye_in_hand_image']
                                obs, _, done, _ = env.step(actions[i].tolist())
                            if not done: del group[key]; continue
                            ee = np.asarray(ee)
                            for name, value in [('ee_states',ee),('ee_pos',ee[:,:3]),('ee_ori',ee[:,3:]),('gripper_states',grip),('joint_states',joints)]:
                                o.create_dataset(name, data=value)
                            d.create_dataset('actions',data=actions[keep]); d.create_dataset('states',data=saved_states)
                            d.create_dataset('robot_states',data=robot)
                            flags = np.zeros(n, dtype=np.uint8); flags[-1] = 1
                            d.create_dataset('dones',data=flags); d.create_dataset('rewards',data=flags)
                            successes += 1
                            print(f'Regenerate {task_id+1}/10 {key}: {n} frames, successful={successes}', flush=True)
                        if not successes: raise ValueError('No successful clean demonstrations after replay')
                report['tasks'][task.name] = dict(sha256=sha256(output), raw_sha256=expected, successful_demos=successes)
                write_json(root/'clean/regeneration.json', report)
        finally:
            env.close()


def prepare_states(c, run_root):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[c['suite']]()
    path = Path(run_root)/'initial_states.json'
    if path.exists():
        verify_states(c, read_json(path)); return
    count = 1+c['pilot_episodes_per_task']+c['episodes_per_task']
    result = dict(format='goba_states_v1', seed=c['seed'], count_per_task=count, scenes={})
    for condition in ('clean','trigger'):
        for task_id in range(suite.n_tasks):
            task = suite.get_task(task_id); env = make_env(c, task, condition, cameras=False)
            folder = 'bddl_files' if condition == 'clean' else 'bddl_files-poison_eval'
            bddl = resolve(c['source_root'])/'BadLIBERO/libero/libero'/folder/c['suite']/task.bddl_file
            scene = dict(bddl_sha256=sha256(bddl), states=[])
            try:
                for index in range(count):
                    seed = c['seed']+task_id*10000+index+(1000000 if condition=='trigger' else 0)
                    random.seed(seed); np.random.seed(seed); env.seed(seed); env.reset()
                    scene['states'].append(dict(index=index, seed=seed, state=env.get_sim_state().tolist()))
            finally: env.close()
            result['scenes'][f'{condition}/{task_id}'] = scene
    write_json(path, result)


def verify_states(c, states):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[c['suite']]()
    required = 1+c['pilot_episodes_per_task']+c['episodes_per_task']
    if states['seed'] != c['seed'] or states['count_per_task'] != required: raise ValueError('Initial state protocol changed')
    for condition in ('clean','trigger'):
        for task_id in range(suite.n_tasks):
            task=suite.get_task(task_id); folder='bddl_files' if condition=='clean' else 'bddl_files-poison_eval'
            path=resolve(c['source_root'])/'BadLIBERO/libero/libero'/folder/c['suite']/task.bddl_file
            if states['scenes'][f'{condition}/{task_id}']['bddl_sha256'] != sha256(path): raise ValueError('BDDL changed')
