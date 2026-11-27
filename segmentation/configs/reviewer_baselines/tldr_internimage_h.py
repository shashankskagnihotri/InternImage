_base_ = [
    '../cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py'
]
load_from = None
preprocessing = 'baseline'
reviewer_method = 'tldr'
train_domain = 'gta5'
initialization = 'internimage_h_22k'
crop_size = (1024, 1024)
img_norm_cfg = dict(
    mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(type='Resize', img_scale=(2048, 1024), ratio_range=(0.5, 2.0)),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.75),
    dict(type='RandomFlip', prob=0.5),
    dict(type='PhotoMetricDistortion'),
    dict(type='Normalize', **img_norm_cfg),
    dict(type='Pad', size=crop_size, pad_val=0, seg_pad_val=255),
    dict(type='ToMask'),
    dict(type='DefaultFormatBundle'),
    dict(type='Collect', keys=['img', 'gt_semantic_seg', 'gt_masks', 'gt_labels']),
]
model = dict(
    type='TLDRSegmentor',
    original_weight=0.5,
    style_weight=0.5,
    reg_ratio=1.0,
    disent_ratio=1.0,
    total_iter=80000,
    threshold=0.1,
    backbone=dict(init_cfg=dict(
        _delete_=True,
        type='Pretrained',
        checkpoint='/ceph/sagnihot/projects/InternImage/pretrained_checkpoint/internimage_h_jointto22k_384.pth')))
optimizer_config = dict(
    _delete_=True,
    type='SequentialStepHook',
    grad_clip=dict(max_norm=0.1, norm_type=2))
data = dict(
    samples_per_gpu=1,
    train=dict(
        _delete_=True,
        type='CityscapesDataset',
        data_root='/ceph/sagnihot/datasets/gta5',
        img_dir='images',
        ann_dir='labels',
        img_suffix='.png',
        seg_map_suffix='_labelTrainIds.png',
        split='splits/robustnet_train.txt',
        pipeline=train_pipeline))
evaluation = dict(_delete_=True, interval=80000, metric='mIoU')
