#!/usr/bin/env python3
"""Mild EED preprocessing of Cityscapes train and train_extra.

The diffusion step is the official ``step_eed_tensorblur`` with the mild
setting from Heinert et al.: contrast 1/15, Gaussian kernel 5, sigma sqrt(5),
tau 0.2, alpha 0.49, 5792 steps. The saved image uses the same clip and
min-max renormalization as ``third_party/eed/process_directory.py``. Only the
step-5792 image is written. Existing outputs are left in place.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault('MPLBACKEND', 'Agg')

EED_ROOT = Path(__file__).resolve().parents[1] / 'third_party' / 'eed'
sys.path.insert(0, str(EED_ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402
from diffusion import Matrix_Container  # noqa: E402
from diffusion_step_rgb import step_eed_tensorblur  # noqa: E402

SOURCE_ROOT = Path('/ceph/sagnihot/datasets/cityscapes/leftImg8bit')
TARGET_ROOT = Path('/ceph/sagnihot/datasets/cityscapes_eed_mild')
N_STEPS = 5792
CONTRAST = 1.0 / 15.0
KERNEL = 5


def link_labels() -> None:
    source = Path('/ceph/sagnihot/datasets/cityscapes')
    for name in ('gtFine', 'refinement_final_trainIds'):
        link = TARGET_ROOT / name
        if link.exists() or link.is_symlink():
            continue
        link.symlink_to(source / name)


def list_images() -> list:
    paths = []
    for split in ('train', 'train_extra'):
        paths.extend(sorted((SOURCE_ROOT / split).rglob('*.png')))
    return paths


def diffuse(path: Path, container, device: str) -> Image.Image:
    image = Image.open(path).convert('RGB')
    picture = 255 * transforms.ToTensor()(image).permute(1, 2, 0).to(device)
    for step in range(N_STEPS):
        picture = step_eed_tensorblur(
            picture, KERNEL, KERNEL ** 0.5, CONTRAST, 1, 0.2, 0.49,
            container, device, step_id=step, verbose=False)
    saved = picture / 255
    saved = torch.clamp(saved, 0, 1)
    span = saved.max() - saved.min()
    if float(span) == 0:
        raise RuntimeError(f'EED output is constant for {path}.')
    saved = (saved - saved.min()) / span
    if not torch.isfinite(saved).all():
        raise RuntimeError(f'EED output is non-finite for {path}.')
    return transforms.ToPILImage()(saved.permute(2, 0, 1).cpu())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--shard', type=int, required=True)
    parser.add_argument('--num-shards', type=int, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit('EED preprocessing requires a GPU.')
    device = 'cuda'
    link_labels()
    images = list_images()
    mine = [path for index, path in enumerate(images) if index % args.num_shards == args.shard]
    print(
        f'shard {args.shard}/{args.num_shards} owns {len(mine)} of {len(images)} images',
        flush=True)
    container = Matrix_Container(3, KERNEL, KERNEL ** 0.5, device)
    done = 0
    started = time.perf_counter()
    for path in mine:
        relative = path.relative_to(SOURCE_ROOT)
        destination = TARGET_ROOT / 'leftImg8bit' / relative
        if destination.is_file() and destination.stat().st_size > 0:
            done += 1
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        image_started = time.perf_counter()
        rendered = diffuse(path, container, device)
        # The temporary name must not end in .png, or a crash would leave a
        # file that later counts as a finished image. PIL still needs an
        # explicit PNG format because it cannot infer one from this name.
        temporary = destination.with_name(destination.name + '.partial')
        rendered.save(temporary, format='PNG')
        os.replace(temporary, destination)
        done += 1
        elapsed = time.perf_counter() - image_started
        print(
            f'shard {args.shard} {done}/{len(mine)} {relative} {elapsed:.1f}s',
            flush=True)
    marker = TARGET_ROOT / 'shards' / f'shard_{args.shard:03d}.done'
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(f'{done}\n')
    print(
        f'shard {args.shard} complete in {time.perf_counter() - started:.1f}s',
        flush=True)


if __name__ == '__main__':
    main()
