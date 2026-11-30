"""Orthonormal 2D DCT and per-band histogram matching for FSDR.

The DCT pair matches ``scipy.fft.dctn`` / ``idctn`` with ``type=2`` and
``norm='ortho'``. FSDR decomposes that spectrum into 64 radial bands.
"""

from __future__ import annotations

import math

import torch


def _dct_1d(x: torch.Tensor) -> torch.Tensor:
    """Orthonormal DCT-II over the last dimension."""
    x_shape = x.shape
    length = x_shape[-1]
    flat = x.contiguous().reshape(-1, length)
    even_odd = torch.cat([flat[:, ::2], flat[:, 1::2].flip([1])], dim=1)
    spectrum = torch.fft.fft(even_odd, dim=-1)
    positions = torch.arange(length, device=x.device, dtype=x.dtype)
    angles = -positions * math.pi / (2 * length)
    transformed = spectrum.real * torch.cos(angles) - spectrum.imag * torch.sin(angles)
    transformed = 2 * transformed
    transformed[:, 0] /= math.sqrt(length) * 2
    transformed[:, 1:] /= math.sqrt(length / 2) * 2
    return transformed.reshape(x_shape)


def _idct_1d(x: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`_dct_1d`."""
    x_shape = x.shape
    length = x_shape[-1]
    flat = x.contiguous().reshape(-1, length) / 2
    flat = flat.clone()
    flat[:, 0] *= math.sqrt(length) * 2
    flat[:, 1:] *= math.sqrt(length / 2) * 2
    positions = torch.arange(length, device=x.device, dtype=x.dtype)
    angles = positions * math.pi / (2 * length)
    cosine = torch.cos(angles)
    sine = torch.sin(angles)
    imaginary = torch.cat([flat[:, :1] * 0, -flat.flip([1])[:, :-1]], dim=1)
    real = flat * cosine - imaginary * sine
    imag = flat * sine + imaginary * cosine
    recovered = torch.fft.irfft(
        torch.complex(real, imag), n=length, dim=-1)
    output = flat.new_zeros(flat.shape)
    output[:, ::2] = recovered[:, :length - (length // 2)]
    output[:, 1::2] = recovered.flip([1])[:, :length // 2]
    return output.reshape(x_shape)


def dct2(image: torch.Tensor) -> torch.Tensor:
    """Orthonormal 2D DCT-II for an NCHW tensor."""
    transformed = _dct_1d(image)
    transformed = _dct_1d(transformed.transpose(-1, -2)).transpose(-1, -2)
    return transformed


def idct2(spectrum: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`dct2`."""
    spatial = _idct_1d(spectrum.transpose(-1, -2)).transpose(-1, -2)
    spatial = _idct_1d(spatial)
    return spatial


def radial_band_index(height: int, width: int, n_bands: int, device) -> torch.Tensor:
    """Band index of every DCT coefficient. Low frequency is at ``(0, 0)``."""
    yy = torch.arange(height, device=device, dtype=torch.float32)
    xx = torch.arange(width, device=device, dtype=torch.float32)
    radius = torch.sqrt(
        (yy[:, None] / max(height - 1, 1)) ** 2
        + (xx[None, :] / max(width - 1, 1)) ** 2)
    radius = radius / radius.max().clamp_min(1e-8)
    bands = torch.clamp((radius * n_bands).long(), max=n_bands - 1)
    return bands


def invariant_band_mask(n_bands: int = 64,
                        low: float = 0.04,
                        high: float = 0.64) -> torch.Tensor:
    """Fig. 2 of FSDR: middle bands are domain-invariant, low and high are not.

    A band is invariant when its center frequency lies in ``[low, high)``.
    """
    centers = (torch.arange(n_bands, dtype=torch.float32) + 0.5) / n_bands
    return (centers >= low) & (centers < high)


def histogram_match(source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Replace ``source`` values by the reference quantile of the same rank.

    This is the CDF histogram match used by FSDR. The result is detached
    because the match is an input randomization, not a parameterized layer.
    """
    source = source.reshape(-1)
    reference = reference.reshape(-1)
    if source.numel() == 0 or reference.numel() == 0:
        return source
    ordered, rank = torch.sort(source)
    reference_ordered = torch.sort(reference).values
    count = ordered.numel()
    ref_count = reference_ordered.numel()
    if ref_count == 1:
        matched = reference_ordered.expand(count)
    else:
        position = torch.linspace(
            0, ref_count - 1, count, device=source.device, dtype=source.dtype)
        lower = position.long()
        upper = torch.clamp(lower + 1, max=ref_count - 1)
        weight = position - lower.to(position.dtype)
        matched = (
            reference_ordered[lower] * (1 - weight)
            + reference_ordered[upper] * weight)
    output = torch.empty_like(ordered)
    output.scatter_(0, rank, matched)
    return output.detach()


N_BANDS = 64
N_COLORS = 3
N_COMPONENTS = N_BANDS * N_COLORS


def expand_band_mask(band_mask: torch.Tensor, n_bands: int = N_BANDS) -> torch.Tensor:
    """Repeat a 64-band mask across RGB as ``index = n_bands * color + band``."""
    if band_mask.numel() == n_bands * N_COLORS:
        return band_mask.reshape(-1).to(dtype=torch.bool)
    if band_mask.numel() != n_bands:
        raise ValueError(
            f'Expected {n_bands} or {n_bands * N_COLORS} mask entries, '
            f'got {band_mask.numel()}.')
    return band_mask.reshape(1, n_bands).expand(N_COLORS, n_bands).reshape(-1).to(
        dtype=torch.bool).contiguous()


def decompose_frequency(image: torch.Tensor, n_bands: int = N_BANDS) -> torch.Tensor:
    """Split a normalized RGB tensor into 192 signed spatial frequency components.

    ``image`` is NCHW. Component ``n_bands * color + band`` is the inverse DCT
    of that color channel with every other band removed. Components are not
    clipped. Summing the 64 components of one color reconstructs that channel.
    """
    if image.ndim != 4 or image.shape[1] != N_COLORS:
        raise ValueError(f'Expected NCHW RGB, got {tuple(image.shape)}.')
    spectrum = dct2(image)
    height, width = spectrum.shape[-2:]
    bands = radial_band_index(height, width, n_bands, image.device)
    band_ids = torch.arange(n_bands, device=image.device).view(n_bands, 1, 1)
    components = image.new_empty(image.shape[0], n_bands * N_COLORS, height, width)
    for color in range(N_COLORS):
        isolated = spectrum[:, color].unsqueeze(1) * (bands == band_ids)
        components[:, color * n_bands:(color + 1) * n_bands] = idct2(isolated)
    return components


def reconstruct_rgb(components: torch.Tensor, n_bands: int = N_BANDS) -> torch.Tensor:
    """Sum the 64 components of each color back into an RGB tensor."""
    if components.ndim != 4 or components.shape[1] != n_bands * N_COLORS:
        raise ValueError(
            f'Expected {(n_bands * N_COLORS)} components, got {tuple(components.shape)}.')
    channels = []
    for color in range(N_COLORS):
        channels.append(components[:, color * n_bands:(color + 1) * n_bands].sum(dim=1))
    return torch.stack(channels, dim=1)


def activation_vector(components: torch.Tensor) -> torch.Tensor:
    """Mean absolute value of each input frequency component. Shape ``[192]``."""
    if components.shape[0] != 1:
        raise RuntimeError('Frequency activation is implemented for batch size 1.')
    return components.detach().abs().mean(dim=(2, 3)).reshape(-1)


def prediction_entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Mean spatial entropy of a softmax over classes. ``logits`` is NCHW."""
    probabilities = torch.softmax(logits, dim=1).clamp_min(1e-8)
    return (-(probabilities * probabilities.log()).sum(dim=1)).mean()


def spectrum_learning_mask(activations: torch.Tensor,
                           entropies: torch.Tensor,
                           portion: float = 0.5) -> torch.Tensor:
    """Binary ``I_SL`` from Huang et al. Section 3.4.

    ``activations`` is ``[B, 192]`` and ``entropies`` is ``[B]``. The published
    ranking value is ``sum_b (-A^b E^b)``. The top ``portion`` of those values
    are the domain-invariant components.
    """
    if activations.ndim != 2:
        raise ValueError(f'Expected activation matrix [B, 192], got {tuple(activations.shape)}.')
    if entropies.shape != (activations.shape[0],):
        raise ValueError(
            f'Entropy batch {tuple(entropies.shape)} does not match '
            f'{activations.shape[0]} reference images.')
    scores = (-activations * entropies.reshape(-1, 1).to(activations.dtype)).sum(dim=0)
    keep = max(1, int(round(float(portion) * scores.numel())))
    chosen = torch.topk(scores, keep).indices
    mask = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
    mask[chosen] = True
    return mask


def spectrum_learning_enabled(train_iter: int, start_iter: int = 24966) -> bool:
    """``L_SL`` is off during the first source epoch and on afterwards."""
    return int(train_iter) >= int(start_iter)


def expand_rgb_projection(weight: torch.Tensor, n_bands: int = N_BANDS) -> torch.Tensor:
    """Repeat RGB conv weights across the 64 bands of each color. No 1/64 scale."""
    if weight.ndim != 4 or weight.shape[1] != N_COLORS:
        raise ValueError(f'Expected an RGB projection, got {tuple(weight.shape)}.')
    expanded = weight.new_empty(
        weight.shape[0], n_bands * N_COLORS, weight.shape[2], weight.shape[3])
    for color in range(N_COLORS):
        expanded[:, color * n_bands:(color + 1) * n_bands] = weight[:, color:color + 1]
    return expanded


def install_frequency_stem(backbone, n_bands: int = N_BANDS) -> None:
    """Replace a 3-channel stem projection with the repeated 192-channel one."""
    conv = backbone.patch_embed.conv1
    components = n_bands * N_COLORS
    if conv.in_channels == components:
        return
    if conv.in_channels != N_COLORS:
        raise RuntimeError(
            f'Cannot expand a stem with {conv.in_channels} input channels.')
    expanded = torch.nn.Conv2d(
        components,
        conv.out_channels,
        kernel_size=conv.kernel_size,
        stride=conv.stride,
        padding=conv.padding,
        bias=conv.bias is not None)
    with torch.no_grad():
        expanded.weight.copy_(expand_rgb_projection(conv.weight.data, n_bands))
        if conv.bias is not None:
            expanded.bias.copy_(conv.bias.data)
    expanded = expanded.to(device=conv.weight.device, dtype=conv.weight.dtype)
    backbone.patch_embed.conv1 = expanded


def randomize_variant_bands(source_01: torch.Tensor,
                            reference_01: torch.Tensor,
                            invariant_bands: torch.Tensor) -> torch.Tensor:
    """Histogram-match variant DCT coefficients, then return to RGB.

    Both images are NCHW in ``[0, 1]``. ``invariant_bands`` is a bool vector of
    length 64 (shared by all colors) or 192 (``64 * color + band``). Invariant
    coefficients are copied unchanged. The returned image is detached.
    """
    if source_01.shape != reference_01.shape:
        raise ValueError(
            f'FSDR source and reference shapes differ: {tuple(source_01.shape)} '
            f'vs {tuple(reference_01.shape)}.')
    if source_01.shape[0] != 1 or source_01.shape[1] != N_COLORS:
        raise RuntimeError('FSDR randomization is implemented for one RGB image.')
    mask = expand_band_mask(invariant_bands)
    source_spectrum = dct2(source_01)
    reference_spectrum = dct2(reference_01)
    bands = radial_band_index(
        source_spectrum.shape[-2], source_spectrum.shape[-1],
        N_BANDS, source_spectrum.device)
    randomized = source_spectrum.clone()
    for index in range(mask.numel()):
        if bool(mask[index].item()):
            continue
        color = index // N_BANDS
        band = index % N_BANDS
        location = bands == band
        if not bool(location.any()):
            continue
        matched = histogram_match(
            source_spectrum[0, color][location],
            reference_spectrum[0, color][location])
        randomized[0, color][location] = matched.to(dtype=randomized.dtype).reshape(-1)
    spatial = idct2(randomized)
    if not torch.isfinite(spatial).all():
        raise RuntimeError('FSDR inverse DCT produced a non-finite image.')
    return spatial.detach()


def band_energy(image_01: torch.Tensor, n_bands: int = 64) -> torch.Tensor:
    """Mean absolute DCT coefficient of each radial band, averaged over channels."""
    spectrum = dct2(image_01)
    bands = radial_band_index(
        spectrum.shape[-2], spectrum.shape[-1], n_bands, spectrum.device)
    energy = spectrum.new_zeros(n_bands)
    for band in range(n_bands):
        location = bands == band
        if bool(location.any()):
            energy[band] = spectrum[0, :, location].abs().mean()
    return energy


def verify_dct_roundtrip(tolerance: float = 1e-4) -> None:
    """Fail loudly if the DCT pair disagrees with itself or with SciPy."""
    generator = torch.Generator().manual_seed(1127)
    sample = torch.rand(1, 3, 32, 40, generator=generator)
    reconstructed = idct2(dct2(sample))
    roundtrip = (reconstructed - sample).abs().max().item()
    if roundtrip > tolerance:
        raise RuntimeError(f'DCT roundtrip error {roundtrip} exceeds {tolerance}.')
    try:
        import numpy as np
        from scipy.fft import dctn, idctn
    except ImportError:
        return
    numpy_image = sample.numpy()
    scipy_spectrum = dctn(numpy_image, type=2, norm='ortho', axes=(-2, -1))
    spectrum_error = np.max(np.abs(dct2(sample).numpy() - scipy_spectrum))
    scipy_image = idctn(scipy_spectrum, type=2, norm='ortho', axes=(-2, -1))
    inverse_error = np.max(np.abs(idct2(torch.from_numpy(scipy_spectrum)).numpy() - scipy_image))
    if spectrum_error > tolerance or inverse_error > tolerance:
        raise RuntimeError(
            f'DCT disagrees with scipy.fft: spectrum {spectrum_error}, '
            f'inverse {inverse_error}.')
