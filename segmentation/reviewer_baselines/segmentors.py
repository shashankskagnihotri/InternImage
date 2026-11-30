"""FSDR, AdvStyle, and TLDR training loops on Mask2Former + InternImage-H.

Each ``train_step`` zeroes gradients, backpropagates every view, and returns
the summed logs. ``SequentialStepHook`` clips and steps. The returned
``loss`` is a detached zero so a normal optimizer hook cannot backward it
again; these configs must set ``optimizer_config.type`` to
``SequentialStepHook``.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from mmseg.models.builder import SEGMENTORS

from mmseg_custom.models.segmentors.encoder_decoder_mask2former import (
    EncoderDecoderMask2Former,
)
from reviewer_baselines.fsdr_frequency import (
    activation_vector,
    decompose_frequency,
    expand_band_mask,
    install_frequency_stem,
    invariant_band_mask,
    prediction_entropy_from_logits,
    randomize_variant_bands,
    spectrum_learning_enabled,
    spectrum_learning_mask,
    verify_dct_roundtrip,
)
from reviewer_baselines.imagenet_index import list_images

_IMAGENET_MEAN = (123.675, 116.28, 103.53)
_IMAGENET_STD = (58.395, 57.12, 57.375)


def _as_floats(log_vars, prefix):
    # _parse_losses already turns the log values into Python floats.
    converted = {}
    for key, value in log_vars.items():
        if torch.is_tensor(value):
            value = value.detach()
        converted[f'{prefix}{key}'] = float(value)
    return converted


def _num_samples(batch):
    metas = batch['img_metas']
    return len(metas)


class _MultiViewSegmentor(EncoderDecoderMask2Former):
    """Shared train step for methods that backward inside the model."""

    def __init__(self, backbone, decode_head, **kwargs):
        super().__init__(backbone, decode_head, **kwargs)
        self.train_iter = 0
        self.register_buffer(
            'imagenet_mean',
            torch.tensor(_IMAGENET_MEAN).view(1, 3, 1, 1),
            persistent=False)
        self.register_buffer(
            'imagenet_std',
            torch.tensor(_IMAGENET_STD).view(1, 3, 1, 1),
            persistent=False)

    def denormalize(self, image):
        return (image * self.imagenet_std.to(image.device)
                + self.imagenet_mean.to(image.device)) / 255.0

    def normalize(self, image_01):
        return (image_01 * 255.0 - self.imagenet_mean.to(image_01.device)
                ) / self.imagenet_std.to(image_01.device)

    def segmentation_loss(self, image, batch):
        losses = super().forward_train(
            image,
            batch['img_metas'],
            batch['gt_semantic_seg'],
            gt_labels=batch['gt_labels'],
            gt_masks=batch['gt_masks'])
        loss, log_vars = self._parse_losses(losses)
        return loss, log_vars

    def backward_views(self, batch):
        raise NotImplementedError

    def train_step(self, data_batch, optimizer, **kwargs):
        optimizer.zero_grad()
        log_vars = self.backward_views(data_batch)
        device = next(self.parameters()).device
        # Already backpropagated. A zero loss keeps the runner contract
        # without giving OptimizerHook a graph to differentiate.
        loss = torch.zeros((), device=device)
        return dict(
            loss=loss,
            log_vars=log_vars,
            num_samples=_num_samples(data_batch))


@SEGMENTORS.register_module()
class AdvStyleSegmentor(_MultiViewSegmentor):
    """One-step adversarial style augmentation, gamma=3.

    Channel statistics follow the paper's pseudo-code: ``Tensor.var`` is the
    unbiased variance, and ``sqrt(var + 1e-5)`` is the scale.     The style step
    ascends the segmentation loss. Model parameters are not updated there.
    ``autograd.grad`` cannot run through InternImage gradient checkpointing,
    so the style loss uses ``backward`` and the resulting parameter gradients
    are discarded before the training views. The model is then trained on the
    original image and the adversarial image. Those two views are backwarded
    separately; their gradients add, which is the same update as the paper's
    concatenated batch at batch size 1.
    """

    def __init__(self, backbone, decode_head, gamma=3.0, **kwargs):
        super().__init__(backbone, decode_head, **kwargs)
        self.gamma = float(gamma)

    def _adversarial_image(self, image, batch):
        mu = image.mean(dim=(2, 3), keepdim=True)
        var = image.var(dim=(2, 3), unbiased=True, keepdim=True)
        sigma = (var + 1e-5).sqrt()
        normalized = ((image - mu) / sigma).detach()
        mu = mu.detach().requires_grad_(True)
        sigma = sigma.detach().requires_grad_(True)
        styled = normalized * sigma + mu
        loss, _ = self.segmentation_loss(styled, batch)
        loss.backward()
        if mu.grad is None or sigma.grad is None:
            raise RuntimeError(
                'AdvStyle did not receive a gradient for the style statistics.')
        grad_mu = mu.grad.detach().clone()
        grad_sigma = sigma.grad.detach().clone()
        self.zero_grad(set_to_none=True)
        mu = (mu + self.gamma * grad_mu).detach()
        sigma = (sigma + self.gamma * grad_sigma).detach()
        return (normalized * sigma + mu).detach()

    def backward_views(self, batch):
        image = batch['img']
        adversarial = self._adversarial_image(image, batch)
        loss, logs = self.segmentation_loss(image, batch)
        loss.backward()
        loss_adv, logs_adv = self.segmentation_loss(adversarial, batch)
        loss_adv.backward()
        output = _as_floats(logs, 'orig_')
        output.update(_as_floats(logs_adv, 'adv_'))
        output['loss'] = output['orig_loss'] + output['adv_loss']
        return output


@SEGMENTORS.register_module()
class FSDRSegmentor(_MultiViewSegmentor):
    """Full FSDR on a 192-channel InternImage-H stem.

    Each RGB channel is split into the same 64 non-overlapping DCT bands and
    inverse-transformed. That gives 192 signed spatial components ordered as
    ``64 * color + band``. Histogram matching stays in the ``[0, 1]`` image.
    InternImage normalization is applied after that match, and the normalized
    tensor is decomposed immediately before the backbone. The same conversion
    is used at inference, without a reference match.

    ``I^SA`` is the fixed mask from Huang et al.: radial centers in
    ``[0.04, 0.64)`` are domain-invariant, repeated across the three colors.
    ``I^SL`` is the Section 3.4 mask ``RS(sum_b (-A^b E^b); p)`` with
    ``p=0.5``. ``A`` is the mean absolute value of each of the 192 input
    components and ``E`` is that reference image's prediction entropy.
    Spectrum learning is off for the first ``sl_start_iter`` iterations, one
    pass over the 24,966 GTA images.
    """

    def __init__(self,
                 backbone,
                 decode_head,
                 imagenet_root='/ceph/sagnihot/datasets/ImageNet1k-full/val',
                 n_bands=64,
                 sl_portion=0.5,
                 sl_batch=4,
                 sl_start_iter=24966,
                 **kwargs):
        super().__init__(backbone, decode_head, **kwargs)
        verify_dct_roundtrip()
        self.n_bands = int(n_bands)
        self.n_components = self.n_bands * 3
        self.sl_portion = float(sl_portion)
        self.sl_batch = int(sl_batch)
        self.sl_start_iter = int(sl_start_iter)
        if self.backbone.patch_embed.conv1.in_channels != self.n_components:
            raise RuntimeError(
                'FSDR InternImage must be built with '
                f'in_chans={self.n_components}.')
        self._fsdr_stem_ready = False
        self.imagenet_paths = list_images(imagenet_root)
        self.register_buffer(
            'sa_invariant',
            expand_band_mask(invariant_band_mask(self.n_bands)),
            persistent=False)
        self.sl_invariant = None
        self._cycle_paths = None

    def init_weights(self):
        """Load the 3-channel 22K stem, then repeat it across 192 components."""
        if self._fsdr_stem_ready:
            super().init_weights()
            return
        conv = self.backbone.patch_embed.conv1
        if conv.in_channels != 3:
            replacement = torch.nn.Conv2d(
                3,
                conv.out_channels,
                kernel_size=conv.kernel_size,
                stride=conv.stride,
                padding=conv.padding,
                bias=conv.bias is not None)
            replacement = replacement.to(
                device=conv.weight.device, dtype=conv.weight.dtype)
            self.backbone.patch_embed.conv1 = replacement
        super().init_weights()
        install_frequency_stem(self.backbone, self.n_bands)
        if self.backbone.patch_embed.conv1.in_channels != self.n_components:
            raise RuntimeError('FSDR stem was not expanded to 192 channels.')
        self._fsdr_stem_ready = True

    def extract_feat(self, img):
        channels = int(img.shape[1])
        if channels == 3:
            img = decompose_frequency(img, self.n_bands)
        elif channels != self.n_components:
            raise RuntimeError(
                f'FSDR expected 3 or {self.n_components} channels, got {channels}.')
        return super().extract_feat(img)

    def _load_reference(self, path, height, width, device):
        with Image.open(path) as handle:
            image = handle.convert('RGB').resize((width, height), Image.BILINEAR)
        array = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return array.unsqueeze(0).to(device)

    def _update_spectrum_mask(self, paths, height, width, device, img_metas):
        """Rank 192 components from reference forwards. Weights stay fixed."""
        activations = []
        entropies = []
        was_training = self.training
        self.eval()
        try:
            with torch.no_grad():
                for path in paths:
                    reference_01 = self._load_reference(path, height, width, device)
                    components = decompose_frequency(
                        self.normalize(reference_01), self.n_bands)
                    logits = self.encode_decode(components, img_metas)
                    entropies.append(prediction_entropy_from_logits(logits))
                    activations.append(activation_vector(components))
                mask = spectrum_learning_mask(
                    torch.stack(activations, dim=0),
                    torch.stack(entropies, dim=0),
                    self.sl_portion)
        finally:
            self.train(was_training)
        self.zero_grad(set_to_none=True)
        self.sl_invariant = mask.detach()
        return int(self.sl_invariant.sum().item())

    def _sl_reference_path(self, height, width, device, img_metas):
        if not spectrum_learning_enabled(self.train_iter, self.sl_start_iter):
            return None
        position = (self.train_iter - self.sl_start_iter) % self.sl_batch
        if position == 0 or self._cycle_paths is None or self.sl_invariant is None:
            choice = np.random.choice(
                len(self.imagenet_paths), self.sl_batch, replace=False)
            self._cycle_paths = [self.imagenet_paths[int(index)] for index in choice]
            self._update_spectrum_mask(
                self._cycle_paths, height, width, device, img_metas)
        return self._cycle_paths[position]

    def backward_views(self, batch):
        image = batch['img']
        if image.shape[0] != 1:
            raise RuntimeError('FSDR training expects samples_per_gpu=1.')
        height, width = image.shape[-2:]
        device = image.device
        source_01 = self.denormalize(image).detach()
        sl_path = self._sl_reference_path(
            height, width, device, batch['img_metas'])
        sa_path = self.imagenet_paths[int(np.random.randint(len(self.imagenet_paths)))]
        sa_reference = self._load_reference(sa_path, height, width, device)
        sa_image = self.normalize(randomize_variant_bands(
            source_01, sa_reference, self.sa_invariant))
        self.zero_grad(set_to_none=True)
        loss, logs = self.segmentation_loss(image, batch)
        if not torch.isfinite(loss):
            raise RuntimeError('FSDR original loss is not finite.')
        loss.backward()
        loss_sa, logs_sa = self.segmentation_loss(sa_image, batch)
        if not torch.isfinite(loss_sa):
            raise RuntimeError('FSDR spectrum-analysis loss is not finite.')
        loss_sa.backward()
        output = _as_floats(logs, 'orig_')
        output.update(_as_floats(logs_sa, 'sa_'))
        output['loss'] = output['orig_loss'] + output['sa_loss']
        if sl_path is not None:
            sl_reference = self._load_reference(sl_path, height, width, device)
            sl_image = self.normalize(randomize_variant_bands(
                source_01, sl_reference, self.sl_invariant))
            loss_sl, logs_sl = self.segmentation_loss(sl_image, batch)
            if not torch.isfinite(loss_sl):
                raise RuntimeError('FSDR spectrum-learning loss is not finite.')
            loss_sl.backward()
            output.update(_as_floats(logs_sl, 'sl_'))
            output['loss'] += output['sl_loss']
            output['sl_invariant_count'] = float(self.sl_invariant.sum().item())
        else:
            output['sl_loss'] = 0.0
            output['sl_invariant_count'] = 0.0
        return output


@SEGMENTORS.register_module()
class TLDRSegmentor(_MultiViewSegmentor):
    """PhotoWCT stylization with TLDR's texture losses.

    The task loss is ``0.5 * L(original) + 0.5 * L(stylized)``. Texture
    regularization compares gram matrices of the training features with a
    frozen copy of the ImageNet-22K InternImage-H. Texture generalization
    compares the stylized grams with grams of another ImageNet image on the
    bands where the stylized gram exceeds the source gram by ``threshold``.
    Both auxiliary losses anneal with ``max(0, ratio - iter / 80000)``.

    PhotoWCT is fed ``[0, 1]`` RGB. The segmentor input is denormalized before
    stylization and normalized again after, because the VGG weights expect
    that range and InternImage expects ImageNet normalization. The official
    ``squeeze(0)`` is removed so the batched WCT kernels run at batch size 1.
    The frozen backbone is not a registered submodule, so AdamW cannot decay
    it. It is reloaded from the 22K checkpoint on every construction, including
    resume. The two task views are backwarded separately after both graphs
    exist, which is the same gradient as TLDR's sequential backwards and is
    compatible with InternImage checkpointing.
    """

    def __init__(self,
                 backbone,
                 decode_head,
                 imagenet_root='/ceph/sagnihot/datasets/ImageNet1k-full/val',
                 photo_wct_path=(
                     '/ceph/sagnihot/projects/InternImage/pretrained_checkpoint/'
                     'photo_wct.pth'),
                 backbone_checkpoint=(
                     '/ceph/sagnihot/projects/InternImage/pretrained_checkpoint/'
                     'internimage_h_jointto22k_384.pth'),
                 original_weight=0.5,
                 style_weight=0.5,
                 reg_ratio=1.0,
                 disent_ratio=1.0,
                 reg_layers=(0, 1, 2, 3),
                 disent_layers=(0, 1),
                 reg_lambda=(0.005, 0.0005, 5e-5, 5e-6),
                 disent_lambda=(0.005, 0.0005, 5e-5, 5e-6),
                 total_iter=80000,
                 threshold=0.1,
                 **kwargs):
        super().__init__(backbone, decode_head, **kwargs)
        from reviewer_baselines.photowct.photo_wct import PhotoWCT
        from mmseg.models import builder

        self.original_weight = float(original_weight)
        self.style_weight = float(style_weight)
        self.reg_ratio = float(reg_ratio)
        self.disent_ratio = float(disent_ratio)
        self.reg_layers = tuple(reg_layers)
        self.disent_layers = tuple(disent_layers)
        self.reg_lambda = tuple(float(value) for value in reg_lambda)
        self.disent_lambda = tuple(float(value) for value in disent_lambda)
        self.total_iter = int(total_iter)
        self.threshold = float(threshold)
        self.imagenet_paths = list_images(imagenet_root)
        self.backbone_checkpoint = backbone_checkpoint

        photowct = PhotoWCT()
        state = torch.load(photo_wct_path, map_location='cpu')
        if isinstance(state, dict) and 'state_dict' in state:
            state = state['state_dict']
        photowct.load_state_dict(state)
        photowct.eval()
        for param in photowct.parameters():
            param.requires_grad = False
        self.p_wct = photowct

        from mmcv import ConfigDict
        frozen_cfg = dict(backbone)
        frozen_cfg['init_cfg'] = ConfigDict(
            type='Pretrained', checkpoint=backbone_checkpoint)
        frozen = builder.build_backbone(frozen_cfg)
        # build_backbone may store init_cfg as a plain dict. InternImage
        # reads init_cfg.checkpoint, which a dict does not provide.
        frozen.init_cfg = ConfigDict(
            type='Pretrained', checkpoint=backbone_checkpoint)
        frozen.eval()
        for param in frozen.parameters():
            param.requires_grad = False
        object.__setattr__(self, 'imnet_model', frozen)

    def init_weights(self):
        super().init_weights()
        self.imnet_model.init_weights()
        self.imnet_model.eval()
        for param in self.imnet_model.parameters():
            param.requires_grad = False
        self.p_wct.eval()
        for param in self.p_wct.parameters():
            param.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        self.p_wct.eval()
        self.imnet_model.eval()
        return self

    def _frozen(self):
        device = next(self.parameters()).device
        if next(self.imnet_model.parameters()).device != device:
            self.imnet_model.to(device)
        self.imnet_model.eval()
        return self.imnet_model

    def _sample_style(self, height, width, device):
        path = self.imagenet_paths[int(np.random.randint(len(self.imagenet_paths)))]
        with Image.open(path) as handle:
            image = handle.convert('RGB').resize((width, height), Image.BILINEAR)
        array = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        return array.unsqueeze(0).to(device)

    def _stylize(self, image, style_01):
        content_01 = self.denormalize(image).clamp(0, 1)
        # A random ImageNet style is drawn every step. If whitening overflows,
        # another draw from that same pool is the same training procedure.
        styles = [style_01]
        for _ in range(3):
            styles.append(self._sample_style(
                style_01.shape[-2], style_01.shape[-1], style_01.device))
        for candidate in styles:
            stylized = self.p_wct(
                content_01, candidate, np.asarray([]), np.asarray([]))
            if torch.isfinite(stylized).all():
                return self.normalize(stylized.clamp(0, 1))
        print('PhotoWCT fell back to the original image', flush=True)
        return self.normalize(content_01)

    def _decode_features(self, features, batch):
        return self._decode_head_forward_train(
            features,
            batch['img_metas'],
            batch['gt_semantic_seg'],
            gt_labels=batch['gt_labels'],
            gt_masks=batch['gt_masks'])

    @staticmethod
    def _gram(features):
        batch, channels, height, width = features.shape
        flattened = features.reshape(batch, channels, height * width)
        return torch.bmm(flattened, flattened.transpose(1, 2)).div(height * width)

    def _gram_pack(self, source_feats, stylized_feats):
        source_grams = []
        stylized_grams = []
        masks = []
        for layer in range(4):
            source_gram = self._gram(source_feats[layer])
            stylized_gram = self._gram(stylized_feats[layer])
            with torch.no_grad():
                mask = (stylized_gram.detach() - source_gram.detach()) > self.threshold
            source_grams.append(source_gram)
            stylized_grams.append(stylized_gram)
            masks.append(mask)
        return source_grams, stylized_grams, masks

    def _anneal(self, ratio):
        return max(0.0, ratio - float(self.train_iter) / float(self.total_iter))

    def _texture_loss(self, source_grams, image):
        with torch.no_grad():
            # The frozen copy is the backbone, whose forward returns the
            # four feature maps. extract_feat belongs to the segmentor.
            frozen_feats = self._frozen()(image)
            frozen_feats = [feat.detach() for feat in frozen_feats]
        distance = source_grams[0].new_zeros(())
        for layer in self.reg_layers:
            distance = distance + self._gram_distance(
                source_grams[layer], self._gram(frozen_feats[layer])
            ) * self.reg_lambda[layer]
        return distance * self._anneal(self.reg_ratio)

    def _disentangle_loss(self, stylized_grams, style_image, masks):
        style_feats = self.extract_feat(style_image)
        distance = stylized_grams[0].new_zeros(())
        for layer in self.disent_layers:
            distance = distance + self._gram_distance(
                self._gram(style_feats[layer]),
                stylized_grams[layer],
                masks[layer],
            ) * self.disent_lambda[layer]
        return distance * self._anneal(self.disent_ratio)

    @staticmethod
    def _gram_distance(first, second, mask=None):
        difference = first - second
        if mask is not None:
            difference = difference * mask.to(difference.dtype)
        channels = first.shape[1]
        return torch.norm(difference, p=2) / channels

    def backward_views(self, batch):
        image = batch['img']
        if image.shape[0] != 1:
            raise RuntimeError('TLDR training expects samples_per_gpu=1.')
        clean_feats = self.extract_feat(image)
        clean_loss, clean_logs = self._parse_losses(
            self._decode_features(clean_feats, batch))
        clean_loss = clean_loss * self.original_weight

        style_01 = self._sample_style(image.shape[-2], image.shape[-1], image.device)
        with torch.no_grad():
            stylized = self._stylize(image, style_01)
        stylized_feats = self.extract_feat(stylized)
        stylized_loss, stylized_logs = self._parse_losses(
            self._decode_features(stylized_feats, batch))
        stylized_loss = stylized_loss * self.style_weight

        source_grams, stylized_grams, masks = self._gram_pack(
            clean_feats, stylized_feats)
        texture = self._texture_loss(source_grams, image)
        disentangle = self._disentangle_loss(
            stylized_grams, self.normalize(style_01), masks)
        (clean_loss + texture).backward()
        (stylized_loss + disentangle).backward()

        output = _as_floats(clean_logs, 'orig_')
        output.update(_as_floats(stylized_logs, 'stylized_'))
        output['textreg_loss'] = float(texture.detach())
        output['disent_loss'] = float(disentangle.detach())
        output['loss'] = (
            output['orig_loss'] * self.original_weight
            + output['stylized_loss'] * self.style_weight
            + output['textreg_loss']
            + output['disent_loss'])
        return output
