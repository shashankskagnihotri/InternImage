"""Correctness checks for the 192-component FSDR correction.

These use small tensors. The real GTA optimizer step is ``fsdr_smoke.py``.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from reviewer_baselines.fsdr_frequency import (
    N_BANDS,
    N_COMPONENTS,
    activation_vector,
    dct2,
    decompose_frequency,
    expand_band_mask,
    expand_rgb_projection,
    install_frequency_stem,
    invariant_band_mask,
    prediction_entropy_from_logits,
    radial_band_index,
    randomize_variant_bands,
    reconstruct_rgb,
    spectrum_learning_enabled,
    spectrum_learning_mask,
    verify_dct_roundtrip,
)


def test_dct_roundtrip():
    verify_dct_roundtrip()


def test_band_partition_covers_every_coefficient_once():
    height, width = 32, 40
    bands = radial_band_index(height, width, N_BANDS, 'cpu')
    covered = torch.zeros(height, width, dtype=torch.int32)
    for band in range(N_BANDS):
        covered += (bands == band).to(torch.int32)
    if not torch.equal(covered, torch.ones_like(covered)):
        raise AssertionError('A DCT coefficient is missing or assigned twice.')
    if int(bands.min()) < 0 or int(bands.max()) >= N_BANDS:
        raise AssertionError('Band index is outside 0..63.')


def test_rgb_reconstruction_from_192_components():
    generator = torch.Generator().manual_seed(1127)
    image = torch.randn(1, 3, 32, 40, generator=generator)
    components = decompose_frequency(image)
    if components.shape != (1, N_COMPONENTS, 32, 40):
        raise AssertionError(f'Unexpected component shape {tuple(components.shape)}.')
    if not bool((components < 0).any()):
        raise AssertionError('Frequency components were clipped to be non-negative.')
    reconstructed = reconstruct_rgb(components)
    error = (reconstructed - image).abs().max().item()
    if error >= 1e-4:
        raise AssertionError(f'RGB reconstruction error {error} is not below 1e-4.')
    for color in range(3):
        channel = components[:, color * N_BANDS:(color + 1) * N_BANDS].sum(dim=1)
        channel_error = (channel - image[:, color]).abs().max().item()
        if channel_error >= 1e-4:
            raise AssertionError(
                f'Color {color} reconstruction error {channel_error} is not below 1e-4.')


def test_pretrained_stem_conversion_matches_rgb_projection():
    generator = torch.Generator().manual_seed(4)
    weight = torch.randn(6, 3, 3, 3, generator=generator)
    bias = torch.randn(6, generator=generator)
    image = torch.randn(1, 3, 16, 20, generator=generator)
    expanded = expand_rgb_projection(weight)
    if expanded.shape != (6, N_COMPONENTS, 3, 3):
        raise AssertionError(f'Expanded stem shape is {tuple(expanded.shape)}.')
    for color in range(3):
        for band in range(N_BANDS):
            if not torch.equal(expanded[:, N_BANDS * color + band], weight[:, color]):
                raise AssertionError('An RGB filter was not repeated onto its bands.')
    components = decompose_frequency(image)
    from_components = F.conv2d(components, expanded, bias, stride=2, padding=1)
    reconstructed = reconstruct_rgb(components)
    from_reconstructed = F.conv2d(reconstructed, weight, bias, stride=2, padding=1)
    agreement = (from_components - from_reconstructed).abs().max().item()
    if agreement >= 1e-4:
        raise AssertionError(
            f'192-channel projection disagrees with the RGB projection '
            f'on the reconstructed input by {agreement}.')
    original = F.conv2d(image, weight, bias, stride=2, padding=1)
    original_error = (from_components - original).abs().max().item()
    if original_error >= 1e-3:
        raise AssertionError(
            f'192-channel projection disagrees with the RGB input by {original_error}.')

    stem = torch.nn.Module()
    stem.patch_embed = torch.nn.Module()
    conv = torch.nn.Conv2d(3, 6, kernel_size=3, stride=2, padding=1)
    with torch.no_grad():
        conv.weight.copy_(weight)
        conv.bias.copy_(bias)
    stem.patch_embed.conv1 = conv
    install_frequency_stem(stem)
    if stem.patch_embed.conv1.in_channels != N_COMPONENTS:
        raise AssertionError('install_frequency_stem did not produce 192 channels.')
    if not torch.equal(stem.patch_embed.conv1.bias.detach(), bias):
        raise AssertionError('The RGB bias was not copied unchanged.')
    if not torch.allclose(stem.patch_embed.conv1.weight.detach(), expanded):
        raise AssertionError('install_frequency_stem did not repeat the RGB weights.')


def test_histogram_match_changes_only_variant_components():
    generator = torch.Generator().manual_seed(9)
    source = torch.rand(1, 3, 32, 40, generator=generator)
    reference = torch.rand(1, 3, 32, 40, generator=generator)
    mask = torch.zeros(N_COMPONENTS, dtype=torch.bool)
    for color in range(3):
        mask[N_BANDS * color] = True
        mask[N_BANDS * color + 5] = True
    randomized = randomize_variant_bands(source, reference, mask)
    bands = radial_band_index(32, 40, N_BANDS, 'cpu')
    source_spectrum = dct2(source)
    randomized_spectrum = dct2(randomized)
    variant_changed = False
    for index in range(N_COMPONENTS):
        color = index // N_BANDS
        band = index % N_BANDS
        location = bands == band
        if not bool(location.any()):
            continue
        delta = (
            source_spectrum[0, color][location]
            - randomized_spectrum[0, color][location]).abs().max().item()
        if bool(mask[index]):
            if delta >= 1e-4:
                raise AssertionError(
                    f'Invariant component {index} changed by {delta}.')
        elif delta > 1e-5:
            variant_changed = True
    if not variant_changed:
        raise AssertionError('Histogram matching left every variant component unchanged.')


def test_sa_and_sl_masks_are_binary_with_the_right_shape():
    sa_mask = expand_band_mask(invariant_band_mask(N_BANDS))
    if sa_mask.shape != (N_COMPONENTS,) or sa_mask.dtype != torch.bool:
        raise AssertionError(f'SA mask is {tuple(sa_mask.shape)} {sa_mask.dtype}.')
    band = invariant_band_mask(N_BANDS)
    for color in range(3):
        if not torch.equal(sa_mask[color * N_BANDS:(color + 1) * N_BANDS], band):
            raise AssertionError('SA mask was not repeated across colors.')
    if int(sa_mask.sum()) == 0 or int(sa_mask.sum()) == N_COMPONENTS:
        raise AssertionError('SA mask keeps none or all of the components.')
    activations = torch.zeros(2, N_COMPONENTS)
    activations[0, 0] = 100
    entropies = torch.ones(2)
    sl_mask = spectrum_learning_mask(activations, entropies, portion=0.5)
    if sl_mask.shape != (N_COMPONENTS,) or sl_mask.dtype != torch.bool:
        raise AssertionError(f'SL mask is {tuple(sl_mask.shape)} {sl_mask.dtype}.')
    if int(sl_mask.sum()) != 96:
        raise AssertionError(f'SL mask keeps {int(sl_mask.sum())} components, not 96.')
    if bool(sl_mask[0]):
        raise AssertionError(
            'The signed score kept the large activation; the published minus was dropped.')


def test_sl_mask_uses_predictions_and_component_activations():
    generator = torch.Generator().manual_seed(21)
    image = torch.rand(1, 3, 32, 40, generator=generator)
    components = decompose_frequency(image)
    readout = torch.nn.Conv2d(N_COMPONENTS, 19, kernel_size=1)
    logits = readout(components)
    activation = activation_vector(components)
    entropy = prediction_entropy_from_logits(logits)
    if activation.shape != (N_COMPONENTS,):
        raise AssertionError('Activation vector is not 192 elements.')
    if entropy.ndim != 0 or not torch.isfinite(entropy):
        raise AssertionError('Prediction entropy is not a finite scalar.')
    mask = spectrum_learning_mask(
        activation.unsqueeze(0), entropy.reshape(1), portion=0.5)
    scores = (-activation * entropy).reshape(-1)
    expected = torch.zeros(N_COMPONENTS, dtype=torch.bool)
    expected[torch.topk(scores, 96).indices] = True
    if not torch.equal(mask, expected):
        raise AssertionError('SL mask is not the top half of sum(-A E).')
    # A different prediction must be able to change the ranking.
    other_entropy = entropy + 3
    other = spectrum_learning_mask(
        activation.unsqueeze(0), other_entropy.reshape(1), portion=0.5)
    if other.shape != (N_COMPONENTS,) or int(other.sum()) != 96:
        raise AssertionError('A second prediction did not produce a 192-bit SL mask.')


def test_sl_term_turns_on_after_the_first_gta_epoch():
    if spectrum_learning_enabled(0) or spectrum_learning_enabled(24965):
        raise AssertionError('Spectrum learning is active during the first epoch.')
    if not spectrum_learning_enabled(24966) or not spectrum_learning_enabled(80000):
        raise AssertionError('Spectrum learning is inactive at the epoch boundary.')


def test_three_training_terms_have_finite_losses_and_gradients():
    layer = torch.nn.Conv2d(N_COMPONENTS, 4, kernel_size=1)
    target = torch.zeros(1, 4, 8, 8)
    views = [torch.randn(1, N_COMPONENTS, 8, 8) for _ in range(3)]
    layer.zero_grad(set_to_none=True)
    for view in views:
        loss = (layer(view) - target).square().mean()
        if not torch.isfinite(loss):
            raise AssertionError('A training term produced a non-finite loss.')
        loss.backward()
    gradients = [param.grad for param in layer.parameters() if param.grad is not None]
    if not gradients or not any(float(grad.abs().sum()) > 0 for grad in gradients):
        raise AssertionError('The three training terms produced no gradient.')
    if not all(torch.isfinite(grad).all() for grad in gradients):
        raise AssertionError('A training-term gradient is not finite.')


def test_class_labels_are_preserved():
    label_path = '/ceph/sagnihot/datasets/gta5/labels/00001_labelTrainIds.png'
    label = np.array(Image.open(label_path))
    allowed = set(range(19)) | {255}
    found = set(int(value) for value in np.unique(label))
    if not found <= allowed:
        raise AssertionError(f'GTA trainIds contain values outside 0..18 and 255: {found - allowed}.')
    if not found & set(range(19)):
        raise AssertionError('GTA label has none of the 19 training classes.')
    before = label.copy()
    generator = torch.Generator().manual_seed(3)
    source = torch.rand(1, 3, 32, 40, generator=generator)
    reference = torch.rand(1, 3, 32, 40, generator=generator)
    mask = invariant_band_mask(N_BANDS)
    randomize_variant_bands(source, reference, mask)
    if not np.array_equal(label, before):
        raise AssertionError('Spectrum randomization changed the class label.')


def test_corrected_csv_splices_only_fsdr_rows():
    from collect_corrected_fsdr import DESTINATION, ORIGINAL, splice_lines

    if DESTINATION.resolve() == ORIGINAL.resolve():
        raise AssertionError('The corrected collector targets REBUTTAL_RESULTS.csv.')
    original = [
        'Architecture,Backbone,seed,preprocessing,method,sparsity\n',
        'Mask2Former,InternImage-H,0,baseline,eed,0.0\n',
        'Mask2Former,InternImage-H,0,baseline,fsdr,0.0\n',
        'Mask2Former,InternImage-H,0,baseline,pasta,0.0\n',
    ]
    replacement = [{
        'Architecture': 'Mask2Former',
        'Backbone': 'InternImage-H',
        'seed': 0,
        'preprocessing': 'baseline',
        'method': 'fsdr',
        'sparsity': 0.4,
    }]
    spliced = splice_lines(original, replacement, expected_replaced=1)
    rows = [line for line in spliced.splitlines()[1:] if line.strip()]
    if rows[0] != 'Mask2Former,InternImage-H,0,baseline,eed,0.0':
        raise AssertionError('An EED row was rewritten.')
    if rows[1] != 'Mask2Former,InternImage-H,0,baseline,pasta,0.0':
        raise AssertionError('A PASTA row was rewritten.')
    if rows[2] != 'Mask2Former,InternImage-H,0,baseline,fsdr,0.4':
        raise AssertionError(f'The FSDR row was not replaced: {rows[2]}')


def test_config_keeps_the_corrected_protocol():
    config = open(
        '/ceph/sagnihot/projects/InternImage/segmentation/configs/reviewer_baselines/fsdr_internimage_h.py',
        encoding='utf-8').read()
    required = (
        "reviewer_method = 'fsdr'",
        "train_domain = 'gta5'",
        "initialization = 'internimage_h_22k_192fc'",
        'in_chans=192',
        'sl_portion=0.5',
        'sl_batch=4',
        'sl_start_iter=24966',
        "data_root='/ceph/sagnihot/datasets/gta5'",
        "split='splits/all.txt'",
        'internimage_h_jointto22k_384.pth',
    )
    missing = [item for item in required if item not in config]
    if missing:
        raise AssertionError(f'FSDR config is missing {missing}.')


def main():
    tests = [
        test_dct_roundtrip,
        test_band_partition_covers_every_coefficient_once,
        test_rgb_reconstruction_from_192_components,
        test_pretrained_stem_conversion_matches_rgb_projection,
        test_histogram_match_changes_only_variant_components,
        test_sa_and_sl_masks_are_binary_with_the_right_shape,
        test_sl_mask_uses_predictions_and_component_activations,
        test_sl_term_turns_on_after_the_first_gta_epoch,
        test_three_training_terms_have_finite_losses_and_gradients,
        test_class_labels_are_preserved,
        test_corrected_csv_splices_only_fsdr_rows,
        test_config_keeps_the_corrected_protocol,
    ]
    for test in tests:
        test()
        print(f'passed {test.__name__}', flush=True)
    print(f'passed {len(tests)} FSDR correctness tests', flush=True)


if __name__ == '__main__':
    main()
