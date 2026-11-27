#!/usr/bin/env python3
"""Submit the reviewer-baseline campaign and keep it moving.

This process only calls ``sbatch`` and checks files. It does not train.
A lock file stops two supervisors from submitting the same job. Completed
shards and finished seeds are not submitted again.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path('/ceph/sagnihot/projects/InternImage/segmentation')
STATE = ROOT / 'work_dirs' / 'reviewer_baselines' / 'campaign_state.json'
LOCK = ROOT / 'work_dirs' / 'reviewer_baselines' / 'campaign.lock'
EED_ROOT = Path('/ceph/sagnihot/datasets/cityscapes_eed_mild')
GTA_ALL = Path('/ceph/sagnihot/datasets/gta5/splits/all.txt')
GTA_TRAIN = Path('/ceph/sagnihot/datasets/gta5/splits/robustnet_train.txt')
SOURCE_IMAGES = Path('/ceph/sagnihot/datasets/cityscapes/leftImg8bit')
NUM_SHARDS = 32
METHODS = {
    'eed': {'no_validate': False, 'needs_gta': False, 'needs_eed': True},
    'pasta': {'no_validate': True, 'needs_gta': True, 'needs_eed': False},
    'fsdr': {'no_validate': True, 'needs_gta': True, 'needs_eed': False},
    'advstyle': {'no_validate': True, 'needs_gta': True, 'needs_eed': False},
    'tldr': {'no_validate': True, 'needs_gta': True, 'needs_eed': False},
}


def _run(command):
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f'{command} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout


def queue():
    output = _run([
        'squeue', '-u', os.environ.get('USER', 'sagnihot'), '-h',
        '-o', '%i|%j|%t'])
    jobs = []
    for line in output.splitlines():
        if not line.strip():
            continue
        job_id, name, state = line.split('|')
        array_field = ''
        if '_' in job_id:
            array_field = job_id.split('_', 1)[1].strip('[]')
        jobs.append({
            'id': job_id,
            'name': name,
            'state': state,
            'array': array_field,
        })
    return jobs


def _array_covers(array_field, task):
    text = (array_field or '').strip()
    if text in {'', 'N/A', '*'}:
        return True
    for part in text.split(','):
        part = part.strip()
        if '-' in part:
            start, end = part.split('-', 1)
            if int(start) <= int(task) <= int(end):
                return True
        elif part == str(task):
            return True
    return False


def _active(jobs, name, array_id=None):
    for job in jobs:
        if job['name'] != name or job['state'] not in {'PD', 'R', 'CG', 'CF', 'S', 'RF'}:
            continue
        if array_id is None or _array_covers(job['array'], array_id):
            return True
    return False


def _sbatch(script, args, extra_env):
    export = 'ALL'
    if extra_env:
        export += ',' + ','.join(f'{key}={value}' for key, value in extra_env.items())
    command = ['sbatch', f'--export={export}'] + args + [str(script)]
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        print(f'SUBMIT FAILED {script.name}: {result.stderr.strip() or result.stdout.strip()}', flush=True)
        return False
    print(result.stdout.strip(), flush=True)
    return True


def eed_image_counts():
    cache = EED_ROOT / 'source_count.txt'
    if cache.is_file():
        source = int(cache.read_text().strip())
    else:
        source = 0
        for split in ('train', 'train_extra'):
            source += sum(1 for _ in (SOURCE_IMAGES / split).rglob('*.png'))
        EED_ROOT.mkdir(parents=True, exist_ok=True)
        cache.write_text(f'{source}\n')
    target_root = EED_ROOT / 'leftImg8bit'
    target = sum(1 for path in target_root.rglob('*.png') if path.suffix == '.png') if target_root.exists() else 0
    return source, target


def training_finished(method, seed):
    work = ROOT / 'work_dirs' / 'reviewer_baselines' / method / f'seed_{seed}'
    latest = work / 'latest.pth'
    if not latest.is_file():
        return False
    target = os.path.basename(os.path.realpath(latest))
    return target == 'iter_80000.pth'


def testing_finished(method, seed):
    for sparsity in [f'{index / 10:.1f}' for index in range(10)]:
        csv_path = (
            ROOT / 'work_dirs' / 'testing_reviewer_baselines' / method
            / f'seed_{seed}' / f'sparsity_{sparsity}' / 'post_validation_results.csv')
        if not csv_path.is_file():
            return False
    return True


def _code_mtime(paths):
    existing = [path for path in paths if path.is_file()]
    if not existing:
        return 0
    return max(path.stat().st_mtime for path in existing)


def training_blocked(method, seed):
    """Stop resubmitting a seed whose latest code already crashed.

    A wall-time resume has no failure marker. A new traceback writes one.
    Editing the training code makes the code newer than that marker, so the
    repaired seed can be submitted again.
    """
    marker = (
        ROOT / 'work_dirs' / 'reviewer_baselines' / method
        / f'seed_{seed}' / 'deterministic_failure')
    if not marker.is_file():
        return False
    code = _code_mtime([
        ROOT / 'reviewer_baselines' / 'segmentors.py',
        ROOT / 'reviewer_baselines' / 'imagenet_index.py',
        ROOT / 'reviewer_baselines' / 'hooks.py',
        ROOT / 'reviewer_baselines' / 'transforms.py',
        ROOT / 'reviewer_baselines' / 'train.sbatch',
        ROOT / 'reviewer_baselines' / 'photowct' / 'photo_wct.py',
        ROOT / 'configs' / 'reviewer_baselines' / f'{method}_internimage_h.py',
        ROOT / 'train.py',
    ])
    if marker.stat().st_mtime < code:
        return False
    # A process still running an older PhotoWCT can die on CUDA SVD after this
    # file grew a later fallback. Its traceback does not name that fallback, so
    # it may resume. A crash inside the fallback stays blocked.
    tail = _latest_train_traceback(method, seed)
    source = (ROOT / 'reviewer_baselines' / 'photowct' / 'photo_wct.py').read_text()
    segmentors = (ROOT / 'reviewer_baselines' / 'segmentors.py').read_text()
    if (
            'linalg.svd' in tail
            and '_symmetric_svd' not in tail
            and '_symmetric_svd' in source):
        return False
    # The eigen fallback itself raised before the CPU gesdd / identity path.
    if (
            'covariance SVD failed' in tail
            and '_svd_cpu' not in tail
            and '_svd_cpu' in source):
        return False
    # A process started before the style retry still raises the old message.
    if (
            'PhotoWCT produced a non-finite image.' in tail
            and 'after style retries' not in tail
            and 'after style retries' in segmentors):
        return False
    # The retry still raised before a non-finite stylization kept the photo.
    if (
            'after style retries' in tail
            and 'fell back to the original image' not in tail
            and 'fell back to the original image' in segmentors):
        return False
    return True


def _latest_train_traceback(method, seed):
    needle = f'reviewer_baselines/{method}/seed_{seed}'
    err_dir = ROOT / 'slurm' / 'reviewer_baselines'
    files = sorted(err_dir.glob('train_*.err'), key=lambda path: path.stat().st_mtime, reverse=True)
    for path in files[:40]:
        text = path.read_text(errors='replace')
        if needle not in text:
            continue
        return text[-8000:]
    return ''


def eed_blocked(shard):
    marker = EED_ROOT / 'shards' / f'shard_{shard:03d}.failed'
    if not marker.is_file():
        return False
    code = _code_mtime([
        ROOT / 'reviewer_baselines' / 'run_eed.py',
        ROOT / 'reviewer_baselines' / 'eed_array.sbatch',
    ])
    return marker.stat().st_mtime >= code


def gta_ready():
    return GTA_ALL.is_file() and GTA_TRAIN.is_file()


def eed_ready():
    source, target = eed_image_counts()
    return source > 0 and source == target


def download_running():
    result = subprocess.run(
        ['pgrep', '-f', 'download.visinf.tu-darmstadt.de/data/from_games'],
        check=False, capture_output=True)
    return result.returncode == 0


def zips_complete():
    from reviewer_baselines.gta_zips import expected_paths
    from reviewer_baselines.prepare_gta import _zip_is_complete
    return all(_zip_is_complete(path) for path in expected_paths())


def launch(partitions):
    jobs = queue()
    previous = {}
    if STATE.is_file():
        previous = json.loads(STATE.read_text())
    attempts = {str(key): int(value) for key, value in previous.get('eed_attempts', {}).items()}
    h100 = partitions['h100']
    other = partitions['eed']
    if not gta_ready():
        running = download_running()
        if running:
            print('GTA download still running', flush=True)
        elif not zips_complete():
            subprocess.Popen(
                ['bash', str(ROOT / 'reviewer_baselines' / 'download_gta.sh')],
                cwd='/ceph/sagnihot/datasets/gta5/zips')
            print('started GTA download', flush=True)
        elif not _active(jobs, 'reviewer_prepare_gta'):
            submitted = _sbatch(
                ROOT / 'reviewer_baselines' / 'prepare_gta.sbatch',
                ['--partition', partitions['cpu']],
                {})
            if not submitted:
                _sbatch(
                    ROOT / 'reviewer_baselines' / 'prepare_gta.sbatch',
                    ['--partition', other or h100, '--gres', partitions['eed_gres']],
                    {})
    pending_shards = []
    for shard in range(NUM_SHARDS):
        marker = EED_ROOT / 'shards' / f'shard_{shard:03d}.done'
        if marker.is_file():
            continue
        if _active(jobs, 'eed_mild_cityscapes', str(shard)):
            continue
        if eed_blocked(shard):
            print(f'EED shard {shard} blocked by the current code failure', flush=True)
            continue
        if attempts.get(str(shard), 0) >= 6:
            print(f'EED shard {shard} stopped after 6 submissions', flush=True)
            continue
        pending_shards.append(shard)
    if pending_shards:
        # One array over the unfinished shards. Disjoint outputs, so a new
        # submission never writes a shard that already has a running task.
        listed = ','.join(str(shard) for shard in pending_shards)
        partition = other if other else h100
        gres = partitions['eed_gres'] if other else partitions['h100_gres']
        submitted = _sbatch(
            ROOT / 'reviewer_baselines' / 'eed_array.sbatch',
            [
                '--partition', partition,
                '--gres', gres,
                '--array', listed,
            ],
            {'NUM_SHARDS': str(NUM_SHARDS)})
        if not submitted and partition != h100:
            submitted = _sbatch(
                ROOT / 'reviewer_baselines' / 'eed_array.sbatch',
                [
                    '--partition', h100,
                    '--gres', partitions['h100_gres'],
                    '--array', listed,
                ],
                {'NUM_SHARDS': str(NUM_SHARDS)})
        if submitted:
            for shard in pending_shards:
                attempts[str(shard)] = attempts.get(str(shard), 0) + 1
    for method, spec in METHODS.items():
        if spec['needs_gta'] and not gta_ready():
            continue
        if spec['needs_eed'] and not eed_ready():
            continue
        train_seeds = []
        for seed in range(3):
            if training_finished(method, seed) or _active(jobs, f'tr_{method}', str(seed)):
                continue
            if training_blocked(method, seed):
                print(f'{method} seed {seed} blocked by the current code failure', flush=True)
                continue
            train_seeds.append(str(seed))
        if train_seeds:
            _sbatch(
                ROOT / 'reviewer_baselines' / 'train.sbatch',
                [
                    '--job-name', f'tr_{method}',
                    '--partition', h100,
                    '--array', ','.join(train_seeds),
                ],
                {
                    'METHOD': method,
                    'NO_VALIDATE': '1' if spec['no_validate'] else '0',
                })
        test_seeds = [
            str(seed) for seed in range(3)
            if training_finished(method, seed) and not testing_finished(method, seed)
            and not _active(jobs, f'te_{method}', str(seed))
        ]
        if test_seeds:
            _sbatch(
                ROOT / 'reviewer_baselines' / 'test.sbatch',
                [
                    '--job-name', f'te_{method}',
                    '--partition', h100,
                    '--array', ','.join(test_seeds),
                ],
                {'METHOD': method})
    source, target = eed_image_counts()
    summary = {
        'time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'gta_ready': gta_ready(),
        'eed_images': target,
        'eed_expected': source,
        'eed_attempts': attempts,
        'training_done': {
            method: [training_finished(method, seed) for seed in range(3)]
            for method in METHODS
        },
        'testing_done': {
            method: [testing_finished(method, seed) for seed in range(3)]
            for method in METHODS
        },
    }
    STATE.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE.with_suffix('.tmp')
    temporary.write_text(json.dumps(summary, indent=2) + '\n')
    os.replace(temporary, STATE)
    print(json.dumps(summary), flush=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--h100-partition', default='gpu-vram-94gb')
    parser.add_argument('--h100-gres', default='gpu:nvidia_h100_nvl:1')
    parser.add_argument('--eed-partition', default='gpu-vram-48gb')
    parser.add_argument('--eed-gres', default='gpu:1')
    parser.add_argument('--cpu-partition', default='cpu')
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--interval', type=int, default=600)
    args = parser.parse_args()
    partitions = {
        'h100': args.h100_partition,
        'h100_gres': args.h100_gres,
        'eed': args.eed_partition,
        'eed_gres': args.eed_gres,
        'cpu': args.cpu_partition,
    }
    STATE.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        try:
            existing = int(LOCK.read_text().strip())
            os.kill(existing, 0)
            if existing != os.getpid():
                raise SystemExit(f'Supervisor already running as pid {existing}.')
        except (OSError, ValueError):
            pass
    LOCK.write_text(str(os.getpid()))
    try:
        while True:
            launch(partitions)
            if args.once:
                return
            time.sleep(args.interval)
    finally:
        if LOCK.exists() and LOCK.read_text().strip() == str(os.getpid()):
            LOCK.unlink()


if __name__ == '__main__':
    os.chdir(ROOT)
    main()
