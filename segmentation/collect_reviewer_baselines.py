#!/usr/bin/env python3
"""Collect reviewer-baseline sparsity results into REBUTTAL_RESULTS.csv.

The default rebuttal collector still owns the original 39-model table. This
campaign only replaces rows whose method is one of the five reviewer methods,
and only after that method has all three seeds and all ten sparsity levels.
"""

from __future__ import annotations

import csv
from decimal import Decimal
from pathlib import Path

import pandas as pd

from collect_rebuttal_results import (
    EXPECTED_DATASETS,
    EXPECTED_NUM_SAMPLES,
    SPARSITIES,
    ValidationError,
    WIDE_DATASETS,
    _atomic_write_dataframe,
    _parse_decimal,
    _parse_int,
    _required_value,
)

METHODS = ('eed', 'pasta', 'fsdr', 'advstyle', 'tldr')
SEEDS = (0, 1, 2)
PROTOCOL = {
    'eed': ('cityscapes_train_and_extra', 'scratch', 'best'),
    'pasta': ('gta5', 'internimage_h_22k', 'latest'),
    'fsdr': ('gta5', 'internimage_h_22k', 'latest'),
    'advstyle': ('gta5', 'internimage_h_22k', 'latest'),
    'tldr': ('gta5', 'internimage_h_22k', 'latest'),
}
EXTRA_COLUMNS = ('train_domain', 'initialization')


def _testing_dir(project_root: Path, method: str, seed: int, sparsity: Decimal) -> Path:
    return (
        project_root / 'work_dirs' / 'testing_reviewer_baselines' / method
        / f'seed_{seed}' / f'sparsity_{sparsity}')


def _training_dir(project_root: Path, method: str, seed: int) -> Path:
    return project_root / 'work_dirs' / 'reviewer_baselines' / method / f'seed_{seed}'


def _checkpoint(project_root: Path, method: str, seed: int) -> Path:
    training_dir = _training_dir(project_root, method, seed)
    kind = PROTOCOL[method][2]
    if kind == 'latest':
        path = training_dir / 'latest.pth'
        if not path.is_file():
            raise ValidationError(f'Missing last checkpoint {path}.')
        return path.resolve()
    matches = sorted(training_dir.glob('best_mIoU_iter_*.pth'))
    if len(matches) != 1:
        raise ValidationError(
            f'Expected one best checkpoint in {training_dir}, found {len(matches)}.')
    return matches[0].resolve()


def _load_group(project_root: Path, method: str, seed: int, sparsity: Decimal):
    source = _testing_dir(project_root, method, seed, sparsity) / 'post_validation_results.csv'
    if not source.is_file():
        raise ValidationError(f'Missing {source}.')
    with source.open(newline='') as handle:
        reader = csv.DictReader(handle)
        rows = list(reader)
    if len(rows) != len(EXPECTED_DATASETS):
        raise ValidationError(
            f'{source}: expected {len(EXPECTED_DATASETS)} rows, found {len(rows)}.')
    by_dataset = {}
    for row in rows:
        dataset = _required_value(row, 'dataset', str(source))
        if dataset in by_dataset:
            raise ValidationError(f'{source}: duplicate dataset {dataset}.')
        by_dataset[dataset] = row
        if _required_value(row, 'preprocessing', str(source)) != 'baseline':
            raise ValidationError(f'{source}: preprocessing is not baseline.')
        if _required_value(row, 'reviewer_method', str(source)) != method:
            raise ValidationError(f'{source}: reviewer_method is not {method}.')
        domain, initialization, _ = PROTOCOL[method]
        if _required_value(row, 'train_domain', str(source)) != domain:
            raise ValidationError(f'{source}: train_domain does not match {domain}.')
        if _required_value(row, 'initialization', str(source)) != initialization:
            raise ValidationError(
                f'{source}: initialization does not match {initialization}.')
        if _parse_int(_required_value(row, 'seed', str(source)), 'seed', str(source)) != seed:
            raise ValidationError(f'{source}: seed does not match the directory.')
        actual = _parse_decimal(
            _required_value(row, 'sparsity', str(source)), 'sparsity', str(source))
        if actual != sparsity:
            raise ValidationError(f'{source}: sparsity {actual} != {sparsity}.')
        samples = _parse_int(
            _required_value(row, 'num_samples', str(source)), 'num_samples', str(source))
        if samples != EXPECTED_NUM_SAMPLES[dataset]:
            raise ValidationError(
                f'{source}: {dataset} has {samples} samples, '
                f'expected {EXPECTED_NUM_SAMPLES[dataset]}.')
        checkpoint = Path(_required_value(row, 'checkpoint', str(source))).resolve()
        if checkpoint != _checkpoint(project_root, method, seed):
            raise ValidationError(f'{source}: checkpoint does not match the protocol.')
    missing = set(EXPECTED_DATASETS) - set(by_dataset)
    if missing:
        raise ValidationError(f'{source}: missing datasets {sorted(missing)}.')
    return by_dataset


def _wide_row(method, seed, sparsity, by_dataset):
    domain, initialization, _ = PROTOCOL[method]
    wide = {
        'Architecture': 'Mask2Former',
        'Backbone': 'InternImage-H',
        'seed': int(seed),
        'preprocessing': 'baseline',
        'method': method,
        'sparsity': float(sparsity),
        'train_domain': domain,
        'initialization': initialization,
    }
    for dataset, prefix in WIDE_DATASETS:
        source = by_dataset[dataset]
        for metric in ('mIoU', 'mAcc', 'aAcc'):
            wide[f'{prefix}_{metric}'] = float(source[metric])
    timed = (
        by_dataset['cityscapes_val'],
        by_dataset['darkzurich_val'],
        by_dataset['acdc_4_mean'],
    )
    total_time = sum(float(row['forward_time_total_seconds']) for row in timed)
    total_passes = sum(int(row['forward_time_num_passes']) for row in timed)
    expected_passes = (
        EXPECTED_NUM_SAMPLES['cityscapes_val']
        + EXPECTED_NUM_SAMPLES['darkzurich_val']
        + sum(EXPECTED_NUM_SAMPLES[name] for name in (
            'acdc_rain_val', 'acdc_fog_val', 'acdc_night_val', 'acdc_snow_val')))
    if total_passes != expected_passes:
        raise ValidationError(
            f'{method} seed {seed} sparsity {sparsity} timed {total_passes} passes, '
            f'expected {expected_passes}.')
    wide['average_forward_pass_time_seconds'] = total_time / total_passes
    return wide


def complete_methods(project_root: Path):
    """Return wide rows for every method that has its full sparsity matrix."""
    ready = []
    missing = []
    for method in METHODS:
        rows = []
        incomplete = False
        for seed in SEEDS:
            for sparsity in SPARSITIES:
                try:
                    grouped = _load_group(project_root, method, seed, sparsity)
                except ValidationError as exc:
                    missing.append(str(exc))
                    incomplete = True
                    continue
                rows.append(_wide_row(method, seed, sparsity, grouped))
        if not incomplete:
            ready.extend(rows)
    return ready, missing


def merge_results(project_root: Path, new_rows) -> None:
    destination = project_root / 'REBUTTAL_RESULTS.csv'
    if not destination.is_file():
        raise ValidationError(f'Missing {destination}.')
    existing = pd.read_csv(destination)
    for column in EXTRA_COLUMNS:
        if column not in existing.columns:
            existing[column] = ''
    complete = {row['method'] for row in new_rows}
    kept = existing[~existing['method'].isin(complete)].copy()
    added = pd.DataFrame(new_rows)
    for column in kept.columns:
        if column not in added.columns:
            added[column] = ''
    merged = pd.concat([kept, added[kept.columns]], ignore_index=True)
    reviewer_only = project_root / 'work_dirs' / 'reviewer_baselines' / 'reviewer_results.csv'
    _atomic_write_dataframe(reviewer_only, added)
    _atomic_write_dataframe(destination, merged)
    print(f'Wrote {reviewer_only}')
    print(f'Updated {destination} for methods: {", ".join(sorted(complete))}')


def main(args) -> int:
    project_root = args.project_root.expanduser().resolve()
    try:
        rows, missing = complete_methods(project_root)
    except ValidationError as exc:
        print(f'ERROR: {exc}')
        return 1
    print(f'Complete reviewer rows: {len(rows)}')
    if missing:
        print(f'Incomplete groups: {len(missing)}')
        for item in missing[:20]:
            print(f'  {item}')
    if args.check_only or not rows:
        print('No reviewer rows were written.')
        return 0
    try:
        merge_results(project_root, rows)
    except (OSError, ValidationError) as exc:
        print(f'ERROR: {exc}')
        return 1
    return 0
