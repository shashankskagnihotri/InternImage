#!/usr/bin/env python3
"""Write CORRECTED_REBUTTAL_RESULTS.csv by replacing only the FSDR rows.

The original REBUTTAL_RESULTS.csv is read and hashed, never written. Non-FSDR
lines are copied unchanged. The 30 corrected FSDR rows come from
work_dirs/testing_reviewer_baselines_corrected/fsdr.
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
from decimal import Decimal
from pathlib import Path

from collect_rebuttal_results import (
    EXPECTED_DATASETS,
    EXPECTED_NUM_SAMPLES,
    SPARSITIES,
    ValidationError,
    WIDE_DATASETS,
    _parse_decimal,
    _parse_int,
    _required_value,
)
from collect_reviewer_baselines import SEEDS, _wide_row

ROOT = Path('/ceph/sagnihot/projects/InternImage/segmentation')
ORIGINAL = ROOT / 'REBUTTAL_RESULTS.csv'
DESTINATION = ROOT / 'CORRECTED_REBUTTAL_RESULTS.csv'
TRAIN_ROOT = ROOT / 'work_dirs' / 'reviewer_baselines_corrected' / 'fsdr'
TEST_ROOT = ROOT / 'work_dirs' / 'testing_reviewer_baselines_corrected' / 'fsdr'
OLD_FSDR = (ROOT / 'work_dirs' / 'reviewer_baselines' / 'fsdr').resolve()
INITIALIZATION = 'internimage_h_22k_192fc'
EXPECTED_FSDR_ROWS = len(SEEDS) * len(SPARSITIES)
EXPECTED_DATA_ROWS = 540


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _testing_csv(seed: int, sparsity: Decimal) -> Path:
    return (
        TEST_ROOT / f'seed_{seed}' / f'sparsity_{sparsity}'
        / 'post_validation_results.csv')


def _checkpoint(seed: int) -> Path:
    latest = TRAIN_ROOT / f'seed_{seed}' / 'latest.pth'
    if not latest.is_file():
        raise ValidationError(f'Missing corrected checkpoint {latest}.')
    target = Path(os.path.realpath(latest))
    seed_dir = (TRAIN_ROOT / f'seed_{seed}').resolve()
    if target.name != 'iter_80000.pth' or target.parent != seed_dir:
        raise ValidationError(f'{latest} resolves to {target}, not corrected iter_80000.pth.')
    if str(OLD_FSDR) in str(target):
        raise ValidationError(f'{target} is an old FSDR checkpoint.')
    return target


def _finite(value: str, label: str, source: Path) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValidationError(f'{source}: {label} is not a number.') from exc
    if not math.isfinite(number):
        raise ValidationError(f'{source}: {label} is not finite.')
    return number


def load_corrected_group(seed: int, sparsity: Decimal):
    source = _testing_csv(seed, sparsity)
    if not source.is_file():
        raise ValidationError(f'Missing {source}.')
    with source.open(newline='') as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(EXPECTED_DATASETS):
        raise ValidationError(
            f'{source}: expected {len(EXPECTED_DATASETS)} rows, found {len(rows)}.')
    by_dataset = {}
    expected_checkpoint = _checkpoint(seed)
    for row in rows:
        dataset = _required_value(row, 'dataset', str(source))
        if dataset in by_dataset:
            raise ValidationError(f'{source}: duplicate dataset {dataset}.')
        by_dataset[dataset] = row
        if _required_value(row, 'reviewer_method', str(source)) != 'fsdr':
            raise ValidationError(f'{source}: reviewer_method is not fsdr.')
        if _required_value(row, 'train_domain', str(source)) != 'gta5':
            raise ValidationError(f'{source}: train_domain is not gta5.')
        if _required_value(row, 'initialization', str(source)) != INITIALIZATION:
            raise ValidationError(
                f'{source}: initialization is not {INITIALIZATION}.')
        if _required_value(row, 'preprocessing', str(source)) != 'baseline':
            raise ValidationError(f'{source}: preprocessing is not baseline.')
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
        if checkpoint != expected_checkpoint:
            raise ValidationError(
                f'{source}: checkpoint {checkpoint} is not {expected_checkpoint}.')
        for metric in ('mIoU', 'mAcc', 'aAcc'):
            _finite(_required_value(row, metric, str(source)), metric, source)
    missing = set(EXPECTED_DATASETS) - set(by_dataset)
    if missing:
        raise ValidationError(f'{source}: missing datasets {sorted(missing)}.')
    return by_dataset


def corrected_fsdr_rows():
    rows = []
    seen = set()
    for seed in SEEDS:
        for sparsity in SPARSITIES:
            key = (seed, str(sparsity))
            if key in seen:
                raise ValidationError(f'Duplicate corrected FSDR key {key}.')
            seen.add(key)
            grouped = load_corrected_group(seed, sparsity)
            wide = _wide_row('fsdr', seed, sparsity, grouped)
            wide['initialization'] = INITIALIZATION
            wide['train_domain'] = 'gta5'
            for column, value in wide.items():
                if isinstance(value, float) and not math.isfinite(value):
                    raise ValidationError(f'Non-finite {column} for {key}.')
            rows.append(wide)
    if len(rows) != EXPECTED_FSDR_ROWS or len(seen) != EXPECTED_FSDR_ROWS:
        raise ValidationError(
            f'Expected {EXPECTED_FSDR_ROWS} corrected FSDR rows, found {len(rows)}.')
    return rows


def _method_of(line: str) -> str:
    return next(csv.reader([line]))[4]


def splice_lines(original_lines, new_lines, expected_replaced=EXPECTED_FSDR_ROWS):
    if not original_lines:
        raise ValidationError('The original CSV is empty.')
    header = original_lines[0].rstrip('\r\n')
    columns = next(csv.reader([header]))
    kept = []
    replaced = 0
    for line in original_lines[1:]:
        if not line.strip():
            continue
        if _method_of(line) == 'fsdr':
            replaced += 1
            continue
        kept.append(line if line.endswith('\n') else line + '\n')
    if replaced != expected_replaced:
        raise ValidationError(
            f'Expected to replace {expected_replaced} FSDR rows, found {replaced}.')
    if len(kept) + len(new_lines) != len(kept) + expected_replaced:
        raise ValidationError('Corrected FSDR row count does not match the replaced rows.')
    buffer = []
    writer_stream = _ListStream(buffer)
    writer = csv.DictWriter(writer_stream, fieldnames=columns, lineterminator='\n', extrasaction='raise')
    for row in new_lines:
        missing = [column for column in columns if column not in row]
        if missing:
            raise ValidationError(f'A corrected FSDR row is missing {missing}.')
        writer.writerow({column: row[column] for column in columns})
    written = ''.join(buffer)
    if written and not written.endswith('\n'):
        written += '\n'
    new_row_lines = [line + '\n' for line in written.splitlines() if line.strip()]
    if len(new_row_lines) != expected_replaced:
        raise ValidationError(
            f'Wrote {len(new_row_lines)} corrected FSDR rows, expected {expected_replaced}.')
    output = [header + '\n', *kept, *new_row_lines]
    data_rows = [line for line in output[1:] if line.strip()]
    if len(data_rows) != len(kept) + expected_replaced:
        raise ValidationError('Spliced CSV has an unexpected number of data rows.')
    return ''.join(output)


class _ListStream:
    def __init__(self, sink):
        self.sink = sink

    def write(self, text):
        self.sink.append(text)
        return len(text)


def write_corrected_csv() -> str:
    if not ORIGINAL.is_file():
        raise ValidationError(f'Missing {ORIGINAL}.')
    if DESTINATION.resolve() == ORIGINAL.resolve() or DESTINATION.name == ORIGINAL.name:
        raise ValidationError('Refusing to write REBUTTAL_RESULTS.csv.')
    before = _sha256(ORIGINAL)
    rows = corrected_fsdr_rows()
    if len(rows) != EXPECTED_FSDR_ROWS:
        raise ValidationError('Refusing to write before all 30 corrected FSDR rows exist.')
    original_text = ORIGINAL.read_text(encoding='utf-8')
    spliced = splice_lines(original_text.splitlines(keepends=True), rows)
    data_rows = [line for line in spliced.splitlines() if line.strip()][1:]
    if len(data_rows) != EXPECTED_DATA_ROWS:
        raise ValidationError(
            f'Spliced CSV has {len(data_rows)} data rows, expected {EXPECTED_DATA_ROWS}.')
    methods = [_method_of(line) for line in data_rows]
    if methods.count('fsdr') != EXPECTED_FSDR_ROWS:
        raise ValidationError('The spliced CSV does not contain exactly 30 FSDR rows.')
    temporary_name = ''
    try:
        temporary = DESTINATION.with_name(f'.{DESTINATION.name}.tmp')
        temporary_name = str(temporary)
        temporary.write_text(spliced, encoding='utf-8')
        os.replace(temporary, DESTINATION)
    except Exception:
        if temporary_name:
            try:
                Path(temporary_name).unlink()
            except FileNotFoundError:
                pass
        raise
    after = _sha256(ORIGINAL)
    if after != before:
        raise ValidationError(
            f'{ORIGINAL} changed while writing the corrected CSV '
            f'({before} -> {after}).')
    return before


def main() -> int:
    try:
        digest = write_corrected_csv()
    except (OSError, ValidationError, KeyError, ValueError) as exc:
        print(f'ERROR: {exc}')
        return 1
    print(f'Wrote {DESTINATION}')
    print(f'{ORIGINAL.name} sha256 unchanged: {digest}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
