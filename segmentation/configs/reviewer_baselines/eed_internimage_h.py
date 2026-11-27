_base_ = [
    '../cityscapes/mask2former_internimage_h_1024x1024_80k_mapillary2cityscapes.py'
]
load_from = None
preprocessing = 'baseline'
reviewer_method = 'eed'
train_domain = 'cityscapes_train_and_extra'
initialization = 'scratch'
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
model = dict(backbone=dict(init_cfg=None))
data = dict(
    train=dict(datasets=[
        dict(
            type='CityscapesDataset',
            data_root='/ceph/sagnihot/datasets/cityscapes_eed_mild',
            img_dir='leftImg8bit/train',
            ann_dir='gtFine/train',
            pipeline=train_pipeline),
        dict(
            type='CityscapesDataset',
            data_root='/ceph/sagnihot/datasets/cityscapes_eed_mild',
            img_dir='leftImg8bit/train_extra',
            ann_dir='refinement_final_trainIds/train_extra',
            img_suffix='_leftImg8bit.png',
            seg_map_suffix='_leftImg8bit.png',
            pipeline=train_pipeline),
    ]))
