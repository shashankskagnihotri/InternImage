#!/usr/bin/env python3
"""Keep the three corrected FSDR seeds moving until their evaluations exist.

This process only submits its own fsdr192 jobs and reads squeue, sacct, and
the corrected work directories. It does not cancel, hold, or reprioritize any
job, and it never reads a checkpoint from the previous FSDR run.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path('/ceph/sagnihot/projects/InternImage/segmentation')
TRAIN_ROOT = ROOT / 'work_dirs' / 'reviewer_baselines_corrected' / 'fsdr'
TEST_ROOT = ROOT / 'work_dirs' / 'testing_reviewer_baselines_corrected' / 'fsdr'
STATE_PATH = TRAIN_ROOT / 'campaign_state.json'
LOCK_PATH = TRAIN_ROOT / 'campaign.lock'
SMOKE_OK = TRAIN_ROOT / 'smoke_ok'
SEEDS = (0, 1, 2)
SPARSITIES = tuple(f'{index / 10:.1f}' for index in range(10))
ACTIVE = {'PD', 'R', 'CG', 'CF', 'S', 'RF'}
TEMPORARY = ('TIMEOUT', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE', 'CANCELLED')
MAX_TEMPORARY = 5
CODE = (
    ROOT / 'reviewer_baselines' / 'segmentors.py',
    ROOT / 'reviewer_baselines' / 'fsdr_frequency.py',
    ROOT / 'reviewer_baselines' / 'fsdr_smoke.py',
    ROOT / 'reviewer_baselines' / 'hooks.py',
    ROOT / 'reviewer_baselines' / 'fsdr_corrected_train.sbatch',
    ROOT / 'reviewer_baselines' / 'fsdr_corrected_test.sbatch',
    ROOT / 'reviewer_baselines' / 'fsdr_corrected_smoke.sbatch',
    ROOT / 'configs' / 'reviewer_baselines' / 'fsdr_internimage_h.py',
    ROOT / 'mmseg_custom' / 'models' / 'backbones' / 'intern_image.py',
    ROOT / 'train.py',
)


def _run(command):
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError(
            f'{command} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout


def queue():
    output = _run([
        'squeue', '-u', os.environ.get('USER', 'sagnihot'), '-h', '-o', '%i|%j|%t'])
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


def _covers(array_field, task):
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


def active(jobs, name, array_id=None):
    for job in jobs:
        if job['name'] != name or job['state'] not in ACTIVE:
            continue
        if array_id is None or _covers(job['array'], array_id):
            return True
    return False


def sacct_state(job_id):
    if not job_id:
        return ''
    result = subprocess.run(
        ['sacct', '-j', str(job_id), '-X', '-P', '-n', '--format=JobID,State'],
        check=False, text=True, capture_output=True)
    if result.returncode != 0:
        return ''
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        found, state = line.split('|', 1)
        if found == str(job_id):
            return state.split()[0]
    return ''


def _sbatch(script, args):
    command = ['sbatch', '--export=ALL'] + args + [str(script)]
    result = subprocess.run(command, check=False, text=True, capture_output=True)
    if result.returncode != 0:
        print(
            f'SUBMIT FAILED {script.name}: {result.stderr.strip() or result.stdout.strip()}',
            flush=True)
        return ''
    text = result.stdout.strip()
    print(text, flush=True)
    return text.rsplit(' ', 1)[-1]


def code_mtime():
    return max(path.stat().st_mtime for path in CODE if path.is_file())


def _blocked(marker: Path, kind: str, job_id: str) -> bool:
    """Block only a failure of the code that is on disk now.

    A traceback from before the latest edit must not pin the seed. The error
    file is the evidence; rewriting the marker must not make an old failure
    look new.
    """
    if not marker.is_file() or marker.stat().st_mtime < code_mtime():
        return False
    if not job_id:
        return True
    err = _err_path(kind, job_id)
    if err.is_file() and err.stat().st_mtime < code_mtime():
        return False
    return True


def _err_path(kind: str, job_id: str) -> Path:
    directory = ROOT / 'slurm' / 'fsdr_corrected'
    if kind == 'smoke':
        return directory / f'smoke_{job_id}.err'
    parent, task = str(job_id).split('_', 1)
    return directory / f'{kind}_{parent}_{task}.err'


def _err_has_traceback(kind: str, job_id: str) -> bool:
    path = _err_path(kind, job_id)
    if not path.is_file():
        return False
    text = path.read_text(errors='replace')
    if 'Traceback (most recent call last)' not in text:
        return False
    print(f'deterministic traceback in {path.name}', flush=True)
    print('\n'.join(text.splitlines()[-40:]), flush=True)
    return True


def training_checkpoint(seed: int) -> Path:
    latest = TRAIN_ROOT / f'seed_{seed}' / 'latest.pth'
    if not latest.is_file():
        return Path()
    target = Path(os.path.realpath(latest))
    seed_dir = (TRAIN_ROOT / f'seed_{seed}').resolve()
    old = (ROOT / 'work_dirs' / 'reviewer_baselines' / 'fsdr').resolve()
    if target.name != 'iter_80000.pth' or target.parent != seed_dir:
        return Path()
    if str(old) in str(target):
        print(f'refusing old FSDR checkpoint {target}', flush=True)
        return Path()
    return target


def training_finished(seed: int) -> bool:
    return training_checkpoint(seed).is_file()


def testing_finished(seed: int) -> bool:
    for sparsity in SPARSITIES:
        csv_path = (
            TEST_ROOT / f'seed_{seed}' / f'sparsity_{sparsity}'
            / 'post_validation_results.csv')
        if not csv_path.is_file() or csv_path.stat().st_size == 0:
            return False
    return True


def _job(state, kind, seed=None):
    bucket = state.setdefault(kind, {})
    if seed is None:
        return bucket.setdefault('smoke', {'id': '', 'attempts': 0})
    return bucket.setdefault(str(seed), {'id': '', 'attempts': 0})


def _temporary(state_name: str) -> bool:
    return any(state_name.startswith(name) for name in TEMPORARY)


def _consider(state, jobs, kind, seed, finished, script, job_name):
    record = _job(state, kind, seed)
    marker = (
        TRAIN_ROOT / 'smoke_failure' if seed is None
        else TRAIN_ROOT / f'seed_{seed}' / 'deterministic_failure')
    if finished():
        return
    array_id = None if seed is None else seed
    if active(jobs, job_name, array_id):
        print(f'{job_name} {seed if seed is not None else "smoke"} still queued or running', flush=True)
        return
    if record['id'] and any(job['id'] == record['id'] for job in jobs):
        return
    reported = sacct_state(record['id']) if record['id'] else ''
    if reported in {'RUNNING', 'PENDING', 'COMPLETING', 'CONFIGURING'}:
        return
    if _blocked(marker, kind, record['id']):
        print(f'{job_name} {seed} blocked by the current code failure', flush=True)
        return
    err = _err_path(kind, record['id']) if record['id'] else None
    stale_failure = bool(
        reported and err is not None and err.is_file() and err.stat().st_mtime < code_mtime())
    if reported and not stale_failure:
        if reported.startswith('OUT_OF_MEMORY') or _err_has_traceback(kind, record['id']):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f'{reported}\n')
            print(f'{job_name} {seed} failed deterministically ({reported})', flush=True)
            return
        if reported != 'COMPLETED' and not _temporary(reported):
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f'{reported}\n')
            print(f'{job_name} {seed} stopped with {reported}', flush=True)
            return
        if record['attempts'] >= MAX_TEMPORARY and reported != 'COMPLETED':
            print(
                f'{job_name} {seed} reached {MAX_TEMPORARY} temporary resumes; not submitting again',
                flush=True)
            return
        if reported == 'COMPLETED' and not finished():
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text('completed without the expected output\n')
            print(f'{job_name} {seed} completed without its expected output', flush=True)
            return
    args = [] if seed is None else ['--array', str(seed)]
    job_id = _sbatch(script, args)
    if not job_id:
        return
    record['attempts'] = int(record['attempts']) + 1
    record['id'] = job_id if seed is None else f'{job_id}_{seed}'
    print(f'recorded {job_name} {record["id"]} attempt {record["attempts"]}', flush=True)


def launch():
    jobs = queue()
    state = {}
    if STATE_PATH.is_file():
        state = json.loads(STATE_PATH.read_text())
    if not SMOKE_OK.is_file():
        _consider(
            state, jobs, 'smoke', None,
            lambda: SMOKE_OK.is_file(),
            ROOT / 'reviewer_baselines' / 'fsdr_corrected_smoke.sbatch',
            'fsdr192_smoke')
    else:
        for seed in SEEDS:
            if not training_finished(seed):
                _consider(
                    state, jobs, 'train', seed,
                    lambda seed=seed: training_finished(seed),
                    ROOT / 'reviewer_baselines' / 'fsdr_corrected_train.sbatch',
                    'fsdr192_train')
            elif not testing_finished(seed):
                _consider(
                    state, jobs, 'test', seed,
                    lambda seed=seed: testing_finished(seed),
                    ROOT / 'reviewer_baselines' / 'fsdr_corrected_test.sbatch',
                    'fsdr192_test')
            else:
                print(f'seed {seed} training and evaluation are complete', flush=True)
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = STATE_PATH.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(state, indent=2, sort_keys=True) + '\n')
    os.replace(temporary, STATE_PATH)
    return all(training_finished(seed) and testing_finished(seed) for seed in SEEDS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--interval', type=int, default=600)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    TRAIN_ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / 'slurm' / 'fsdr_corrected').mkdir(parents=True, exist_ok=True)
    handle = LOCK_PATH.open('a+')
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print('corrected FSDR supervisor already running', flush=True)
        return
    while True:
        done = launch()
        if done or args.once:
            if done:
                print('corrected FSDR campaign complete', flush=True)
            return
        time.sleep(args.interval)


if __name__ == '__main__':
    main()
