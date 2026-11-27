#!/usr/bin/env python3
"""Unzip Playing for Data and write Cityscapes trainId labels and splits.

Images are hardlinked into ``images/<id>.png``. Labels are class-index PNGs.
The trainId map is the one used by TLDR's ``tools/convert_datasets/gta.py``.
Frames whose label size differs from the image are resized with nearest
neighbors and kept. ``splits/all.txt`` lists every converted frame.
``splits/robustnet_train.txt`` lists the official ``split.mat`` training ids
(12,403), which is the RobustNet split PASTA and TLDR cite.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from reviewer_baselines.gta_zips import expected_paths

ROOT = Path('/ceph/sagnihot/datasets/gta5')
EXTRACTED = ROOT / 'extracted'
IMAGES = ROOT / 'images'
LABELS = ROOT / 'labels'
SPLITS = ROOT / 'splits'
ID_TO_TRAINID = {
    7: 0, 8: 1, 11: 2, 12: 3, 13: 4, 17: 5, 19: 6, 20: 7, 21: 8,
    22: 9, 23: 10, 24: 11, 25: 12, 26: 13, 27: 14, 28: 15,
    31: 16, 32: 17, 33: 18,
}


def _zip_is_complete(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            bad = archive.testzip()
        return bad is None
    except zipfile.BadZipFile:
        return False


def wait_for_zips(poll_seconds: int) -> None:
    pending = expected_paths()
    while True:
        missing = [path for path in pending if not _zip_is_complete(path)]
        if not missing:
            print('ALL_GTA_ZIPS_READY', flush=True)
            return
        print(
            f'waiting for {len(missing)} zip archives, next is {missing[0].name}',
            flush=True)
        time.sleep(poll_seconds)


def extract_zips() -> None:
    EXTRACTED.mkdir(parents=True, exist_ok=True)
    for path in expected_paths():
        marker = EXTRACTED / f'.{path.name}.done'
        if marker.is_file():
            print(f'skip extract {path.name}', flush=True)
            continue
        destination = EXTRACTED / path.stem
        destination.mkdir(parents=True, exist_ok=True)
        print(f'extract {path.name}', flush=True)
        subprocess.run(
            ['unzip', '-n', '-q', str(path), '-d', str(destination)],
            check=True)
        marker.write_text('ok\n')


def _frame_id(path: Path) -> str:
    stem = path.stem
    digits = ''.join(character for character in stem if character.isdigit())
    if not digits:
        raise ValueError(f'Cannot read a frame id from {path}.')
    return f'{int(digits):05d}'


def _is_label(path: Path) -> bool:
    with Image.open(path) as image:
        return image.mode in ('P', 'L', 'I', 'I;16')


def discover_pairs():
    images = {}
    labels = {}
    for path in EXTRACTED.rglob('*.png'):
        if path.name.startswith('.'):
            continue
        frame = _frame_id(path)
        bucket = labels if _is_label(path) else images
        bucket.setdefault(frame, path)
    return images, labels


def _map_label(label: np.ndarray) -> np.ndarray:
    if label.ndim != 2:
        raise ValueError(f'Expected an indexed label, got shape {label.shape}.')
    mapped = np.full(label.shape, 255, dtype=np.uint8)
    for source, target in ID_TO_TRAINID.items():
        mapped[label == source] = target
    return mapped


def convert_pairs(images, labels) -> list:
    IMAGES.mkdir(parents=True, exist_ok=True)
    LABELS.mkdir(parents=True, exist_ok=True)
    mismatch_log = ROOT / 'meta' / 'resolution_mismatches.txt'
    mismatch_log.parent.mkdir(parents=True, exist_ok=True)
    mismatches = []
    frames = sorted(set(images) & set(labels))
    missing_images = sorted(set(labels) - set(images))
    missing_labels = sorted(set(images) - set(labels))
    if missing_images or missing_labels:
        raise RuntimeError(
            f'Unpaired GTA files: {len(missing_images)} labels without images, '
            f'{len(missing_labels)} images without labels.')
    for frame in frames:
        image_path = images[frame]
        label_path = labels[frame]
        destination_image = IMAGES / f'{frame}.png'
        destination_label = LABELS / f'{frame}_labelTrainIds.png'
        if not destination_image.exists():
            try:
                os.link(image_path, destination_image)
            except OSError:
                shutil.copy2(image_path, destination_image)
        if destination_label.exists() and destination_label.stat().st_size > 0:
            continue
        with Image.open(image_path) as image_handle:
            image_size = image_handle.size
        with Image.open(label_path) as label_handle:
            label = np.array(label_handle)
            if label_handle.size != image_size:
                mismatches.append(
                    f'{frame} label {label_handle.size} image {image_size}')
                label_handle = label_handle.resize(image_size, Image.NEAREST)
                label = np.array(label_handle)
        mapped = _map_label(label)
        Image.fromarray(mapped, mode='L').save(destination_label)
    mismatch_log.write_text('\n'.join(mismatches) + ('\n' if mismatches else ''))
    print(f'converted {len(frames)} frames, resized {len(mismatches)} labels', flush=True)
    return frames


def write_splits(frames) -> None:
    import scipy.io
    SPLITS.mkdir(parents=True, exist_ok=True)
    all_path = SPLITS / 'all.txt'
    all_path.write_text(''.join(f'{frame}\n' for frame in frames))
    split_path = next(ROOT.rglob('split.mat'))
    matrix = scipy.io.loadmat(split_path)
    train_ids = [f'{int(value):05d}' for value in matrix['trainIds'].reshape(-1)]
    present = set(frames)
    missing = [frame for frame in train_ids if frame not in present]
    if missing:
        raise RuntimeError(
            f'{len(missing)} RobustNet training ids are absent, first {missing[:5]}.')
    train_path = SPLITS / 'robustnet_train.txt'
    train_path.write_text(''.join(f'{frame}\n' for frame in train_ids))
    if len(frames) != 24966:
        raise RuntimeError(f'Expected 24966 GTA frames, found {len(frames)}.')
    if len(train_ids) != 12403:
        raise RuntimeError(
            f'Expected 12403 RobustNet training ids, found {len(train_ids)}.')
    print(f'wrote {all_path} and {train_path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--wait', action='store_true')
    parser.add_argument('--poll-seconds', type=int, default=120)
    args = parser.parse_args()
    if args.wait:
        wait_for_zips(args.poll_seconds)
    else:
        incomplete = [path for path in expected_paths() if not _zip_is_complete(path)]
        if incomplete:
            raise SystemExit(
                'Incomplete zip archives: ' + ', '.join(path.name for path in incomplete))
    extract_zips()
    images, labels = discover_pairs()
    frames = convert_pairs(images, labels)
    write_splits(frames)


if __name__ == '__main__':
    main()
