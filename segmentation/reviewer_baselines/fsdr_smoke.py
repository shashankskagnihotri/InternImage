"""One real GTA step of the corrected 192-component FSDR model.

Exits 0 only when the pretrained stem repeats correctly, all three loss terms
are finite, some parameter gradient is nonzero, the 19-class label is
unchanged, and the optimizer step finishes.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mmcv_custom  # noqa: F401
import mmseg_custom  # noqa: F401
import reviewer_baselines.hooks  # noqa: F401
import reviewer_baselines.segmentors  # noqa: F401
import reviewer_baselines.transforms  # noqa: F401
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmseg.models import build_segmentor
from mmseg.core import build_optimizer
from mmseg.datasets import build_dataloader, build_dataset
from torch.nn.utils import clip_grad

from reviewer_baselines.fsdr_frequency import expand_rgb_projection


CONFIG = (
    '/ceph/sagnihot/projects/InternImage/segmentation/'
    'configs/reviewer_baselines/fsdr_internimage_h.py')
PRETRAINED = (
    '/ceph/sagnihot/projects/InternImage/pretrained_checkpoint/'
    'internimage_h_jointto22k_384.pth')
MARKER = (
    '/ceph/sagnihot/projects/InternImage/segmentation/'
    'work_dirs/reviewer_baselines_corrected/fsdr/smoke_ok')


def _stem_matches_pretrained(model):
    checkpoint = torch.load(PRETRAINED, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint.get('model', checkpoint))
    matches = [key for key in state if key.endswith('patch_embed.conv1.weight')]
    if not matches:
        raise RuntimeError('22K checkpoint has no patch_embed.conv1.weight.')
    weight_key = (
        'patch_embed.conv1.weight'
        if 'patch_embed.conv1.weight' in matches else matches[0])
    bias_key = weight_key.replace('.weight', '.bias')
    conv = model.backbone.patch_embed.conv1
    if conv.in_channels != 192:
        raise RuntimeError(f'Smoke stem has {conv.in_channels} channels.')
    expected = expand_rgb_projection(state[weight_key].float())
    if not torch.allclose(conv.weight.detach().float().cpu(), expected):
        raise RuntimeError('Trained-from-22K stem is not the repeated RGB projection.')
    if bias_key in state and not torch.allclose(
            conv.bias.detach().float().cpu(), state[bias_key].float()):
        raise RuntimeError('Stem bias was not copied from the 22K checkpoint.')
    for color in range(3):
        base = conv.weight.detach()[:, 64 * color]
        for band in range(64):
            if not torch.equal(conv.weight.detach()[:, 64 * color + band], base):
                raise RuntimeError('RGB filters are not identical across that color\'s bands.')


def _label_tensor(batch):
    label = batch['gt_semantic_seg']
    data = getattr(label, 'data', label)
    if isinstance(data, list):
        data = data[0]
    if isinstance(data, list):
        data = data[0]
    return data


def main():
    cfg = Config.fromfile(CONFIG)
    cfg.model.sl_start_iter = 0
    cfg.data.workers_per_gpu = 0
    model = build_segmentor(
        cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    model.init_weights()
    _stem_matches_pretrained(model)
    model = model.cuda()
    optimizer = build_optimizer(model, cfg.optimizer)
    dataset = build_dataset(cfg.data.train)
    if len(dataset) != 24966:
        raise RuntimeError(f'GTA split has {len(dataset)} images, not 24966.')
    if len(dataset.CLASSES) != 19:
        raise RuntimeError(f'GTA dataset exposes {len(dataset.CLASSES)} classes, not 19.')
    loader = build_dataloader(
        dataset,
        samples_per_gpu=1,
        workers_per_gpu=0,
        num_gpus=1,
        dist=False,
        shuffle=False,
        seed=0,
        persistent_workers=False)
    batch = next(iter(loader))
    labels_before = _label_tensor(batch).clone()
    values = set(int(value) for value in torch.unique(labels_before).tolist())
    if not values <= (set(range(19)) | {255}):
        raise RuntimeError(f'Loaded GTA labels are outside the 19 trainIds: {values}.')
    model.train()
    model.train_iter = 0
    parallel = MMDataParallel(model, device_ids=[0])
    outputs = parallel.train_step(batch, optimizer)
    logs = outputs['log_vars']
    for key in ('orig_loss', 'sa_loss', 'sl_loss'):
        value = float(logs[key])
        if value != value or value in (float('inf'), float('-inf')):
            raise RuntimeError(f'{key} is not finite: {value}.')
    if float(logs['sl_invariant_count']) != 96:
        raise RuntimeError(
            f"SL mask keeps {logs['sl_invariant_count']} components, not 96.")
    gradients = [
        param.grad for param in model.parameters()
        if param.requires_grad and param.grad is not None]
    if not gradients or not any(float(grad.abs().sum()) > 0 for grad in gradients):
        raise RuntimeError('The GTA step produced no gradient.')
    if not all(torch.isfinite(grad).all() for grad in gradients):
        raise RuntimeError('The GTA step produced a non-finite gradient.')
    clip_grad.clip_grad_norm_(
        [param for param in model.parameters() if param.requires_grad],
        max_norm=0.1,
        norm_type=2)
    optimizer.step()
    optimizer.zero_grad()
    if not torch.equal(_label_tensor(batch), labels_before):
        raise RuntimeError('The training step changed the class label.')
    os.makedirs(os.path.dirname(MARKER), exist_ok=True)
    with open(MARKER, 'w', encoding='utf-8') as handle:
        handle.write(
            'orig={orig_loss} sa={sa_loss} sl={sl_loss}\n'.format(**logs))
    print('FSDR smoke step passed', flush=True)


if __name__ == '__main__':
    main()
