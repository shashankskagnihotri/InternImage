"""PASTA and the RobustNet appearance transforms used with it and AdvStyle.

Official PASTA (``third_party/pasta_robustnet/datasets/pasta.py``) uses
``alpha=3``, ``k=2``, ``beta=0.25`` and is applied to the full image before
geometric augmentation. The RobustNet loader then applies
``ColorJitter(0.4, 0.4, 0.4, 0.1)`` with probability 0.5 and, when
``--gblur`` is set, a Gaussian blur on every image.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import gaussian_filter
from torchvision import transforms as tv_transforms

from mmseg.datasets.builder import PIPELINES


def _bgr_uint8_to_pil(image: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(image[:, :, ::-1]))


def _pil_to_bgr_uint8(image: Image.Image) -> np.ndarray:
    rgb = np.asarray(image.convert('RGB'))
    return np.ascontiguousarray(rgb[:, :, ::-1])


@PIPELINES.register_module()
class PASTA(object):
    """Proportional amplitude-spectrum augmentation, applied on every image."""

    def __init__(self, mode='prop', alpha=3.0, k=2.0, beta=0.25):
        self.mode = mode
        self.alpha = float(alpha)
        self.k = float(k)
        self.beta = float(beta)

    def _augment(self, image: Image.Image) -> Image.Image:
        tensor = tv_transforms.ToTensor()(image)
        spectrum = torch.fft.fftn(tensor, dim=[-2, -1])
        amplitude, phase = torch.abs(spectrum), torch.angle(spectrum)
        height, width = amplitude.shape[1:]
        if height % 2 == 1:
            y_range = np.arange(-1 * (height // 2), (height // 2) + 1)
        else:
            y_range = np.concatenate(
                [np.arange(-1 * (height // 2) + 1, 1), np.arange(0, height // 2)])
        if width % 2 == 1:
            x_range = np.arange(-1 * (width // 2), (width // 2) + 1)
        else:
            x_range = np.concatenate(
                [np.arange(-1 * (width // 2) + 1, 1), np.arange(0, width // 2)])
        xx, yy = np.meshgrid(x_range, y_range)
        if self.mode == 'prop':
            radial = np.sqrt(np.square(xx) + np.square(yy))
            radial = radial * (1 / radial.max()) * self.alpha
            radial = np.power(radial, self.k)
            radial = np.tile(radial, (3, 1, 1))
            radial = radial + self.beta
            scale = np.fft.fftshift(radial, axes=[-2, -1])
            amplitude = amplitude * np.random.normal(np.ones(scale.shape), scale)
        else:
            amplitude = amplitude * np.random.normal(
                np.ones(xx.shape), self.beta)
        augmented = torch.fft.ifftn(amplitude * torch.exp(1j * phase), dim=[-2, -1])
        augmented = torch.real(augmented)
        augmented = torch.clip(augmented, 0, 1)
        return tv_transforms.ToPILImage()(augmented)

    def __call__(self, results):
        image = _bgr_uint8_to_pil(results['img'])
        results['img'] = _pil_to_bgr_uint8(self._augment(image))
        return results

    def __repr__(self):
        return (
            f'{self.__class__.__name__}(mode={self.mode}, alpha={self.alpha}, '
            f'k={self.k}, beta={self.beta})')


@PIPELINES.register_module()
class RobustNetColorJitter(object):
    """``ColorJitter(0.4, 0.4, 0.4, 0.1)`` applied with probability 0.5."""

    def __init__(self, brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1,
                 prob=0.5):
        self.jitter = tv_transforms.ColorJitter(
            brightness=brightness, contrast=contrast,
            saturation=saturation, hue=hue)
        self.prob = float(prob)

    def __call__(self, results):
        if np.random.rand() > self.prob:
            return results
        image = _bgr_uint8_to_pil(results['img'])
        results['img'] = _pil_to_bgr_uint8(self.jitter(image))
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}(prob={self.prob})'


@PIPELINES.register_module()
class RobustNetGaussianBlur(object):
    """Always-on Gaussian blur from RobustNet's ``RandomGaussianBlur``.

    Sigma is ``0.15 + U(0, 1) * 1.15``. The blur is applied independently
    per channel, matching ``skimage.filters.gaussian(..., multichannel=True)``
    on a ``[0, 1]`` image.
    """

    def __call__(self, results):
        sigma = 0.15 + float(np.random.rand()) * 1.15
        rgb = results['img'][:, :, ::-1].astype(np.float32) / 255.0
        blurred = gaussian_filter(rgb, sigma=(sigma, sigma, 0))
        uint8 = np.clip(np.round(blurred * 255.0), 0, 255).astype(np.uint8)
        results['img'] = np.ascontiguousarray(uint8[:, :, ::-1])
        return results

    def __repr__(self):
        return f'{self.__class__.__name__}()'
