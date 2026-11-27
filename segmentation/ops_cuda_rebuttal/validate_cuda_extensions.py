#!/usr/bin/env python3
"""Numerically validate the DCNv3 and MMCV CUDA extensions."""

import argparse
from pathlib import Path

import torch


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--expected-root', required=True)
    parser.add_argument(
        '--expected-capability', action='append', required=True,
        help='Allowed CUDA capability; repeat to allow multiple architectures.')
    return parser.parse_args()


def assert_module_from(module, expected_root):
    module_path = Path(module.__file__).resolve()
    if expected_root not in module_path.parents:
        raise RuntimeError(
            f'{module.__name__} loaded from {module_path}, not {expected_root}')
    print(f'{module.__name__}: {module_path}')


def assert_close(name, actual, expected, rtol=1e-2, atol=1e-3):
    torch.cuda.synchronize()
    if not torch.isfinite(actual).all():
        raise RuntimeError(f'{name} contains non-finite values')
    if not torch.allclose(actual, expected, rtol=rtol, atol=atol):
        max_error = (actual - expected).abs().max().item()
        raise RuntimeError(f'{name} mismatch; max absolute error={max_error}')
    max_error = (actual - expected).abs().max().item()
    print(f'{name}: OK (max absolute error={max_error:.3e})')


def validate_dcnv3():
    import DCNv3
    from functions.dcnv3_func import DCNv3Function, dcnv3_core_pytorch

    batch, height, width, groups, channels = 1, 6, 6, 2, 4
    kernel = 3
    points = kernel * kernel
    torch.manual_seed(7)
    input_base = torch.rand(
        batch, height, width, groups * channels, device='cuda') * 0.01
    offset_base = torch.rand(
        batch, height, width, groups * points * 2, device='cuda') * 0.2
    mask_base = torch.rand(
        batch, height, width, groups, points, device='cuda') + 1e-5
    mask_base = (mask_base / mask_base.sum(-1, keepdim=True)).reshape(
        batch, height, width, groups * points)

    reference_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (input_base, offset_base, mask_base)
    ]
    cuda_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (input_base, offset_base, mask_base)
    ]

    reference_output = dcnv3_core_pytorch(
        *reference_inputs, kernel, kernel, 1, 1, 1, 1, 1, 1,
        groups, channels, 1.0)
    reference_grads = torch.autograd.grad(
        reference_output.square().mean(), reference_inputs)

    cuda_output = DCNv3Function.apply(
        *cuda_inputs, kernel, kernel, 1, 1, 1, 1, 1, 1,
        groups, channels, 1.0, 1)
    cuda_grads = torch.autograd.grad(cuda_output.square().mean(), cuda_inputs)
    torch.cuda.synchronize()

    assert_close('DCNv3 forward', cuda_output, reference_output)
    for name, actual, expected in zip(
            ('input', 'offset', 'mask'), cuda_grads, reference_grads):
        assert_close(f'DCNv3 {name} gradient', actual, expected)
    return DCNv3


def validate_mmcv():
    import mmcv._ext
    from mmcv.ops.multi_scale_deform_attn import (
        MultiScaleDeformableAttnFunction,
        multi_scale_deformable_attn_pytorch,
    )

    batch, heads, channels = 1, 2, 4
    queries, levels, points = 3, 2, 2
    shapes = torch.as_tensor([(4, 3), (2, 2)], dtype=torch.long, device='cuda')
    level_start_index = torch.cat(
        (shapes.new_zeros((1, )), shapes.prod(1).cumsum(0)[:-1]))
    spatial_size = int(shapes.prod(1).sum().item())

    torch.manual_seed(11)
    value_base = torch.rand(
        batch, spatial_size, heads, channels, device='cuda') * 0.01
    locations_base = torch.rand(
        batch, queries, heads, levels, points, 2, device='cuda')
    weights_base = torch.rand(
        batch, queries, heads, levels, points, device='cuda') + 1e-5
    weights_base = weights_base / weights_base.sum(
        -1, keepdim=True).sum(-2, keepdim=True)

    reference_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (value_base, locations_base, weights_base)
    ]
    cuda_inputs = [
        tensor.detach().clone().requires_grad_(True)
        for tensor in (value_base, locations_base, weights_base)
    ]

    reference_output = multi_scale_deformable_attn_pytorch(
        reference_inputs[0], shapes, reference_inputs[1], reference_inputs[2])
    reference_grads = torch.autograd.grad(
        reference_output.square().mean(), reference_inputs)

    cuda_output = MultiScaleDeformableAttnFunction.apply(
        cuda_inputs[0], shapes, level_start_index, cuda_inputs[1],
        cuda_inputs[2], 2)
    cuda_grads = torch.autograd.grad(cuda_output.square().mean(), cuda_inputs)
    torch.cuda.synchronize()

    assert_close('MMCV deformable attention forward', cuda_output,
                 reference_output)
    for name, actual, expected in zip(
            ('value', 'sampling-location', 'attention-weight'),
            cuda_grads, reference_grads):
        assert_close(f'MMCV deformable attention {name} gradient',
                     actual, expected)
    return mmcv._ext


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is not available')

    expected_root = Path(args.expected_root).resolve()
    capability = '.'.join(map(str, torch.cuda.get_device_capability()))
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'CUDA capability: {capability}')
    if capability not in args.expected_capability:
        raise RuntimeError(
            f'Expected one of {args.expected_capability}, got {capability}')

    dcnv3_module = validate_dcnv3()
    mmcv_module = validate_mmcv()
    assert_module_from(dcnv3_module, expected_root)
    assert_module_from(mmcv_module, expected_root)
    print('All CUDA extension checks passed.')


if __name__ == '__main__':
    main()
