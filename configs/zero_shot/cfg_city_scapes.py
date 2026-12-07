# SAKI zero-shot evaluation; dataset settings preserve the benchmark protocol.
_base_ = "./base_config.py"

model = dict(
    name_path='cls_city_scapes.txt',
    mode='csa',
)

dataset_type = 'CityscapesDataset'
data_root = 'data/cityscapes'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(4096, 560), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

test_dataloader = dict(
    batch_size=1,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type="DefaultSampler", shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=data_root,
        data_prefix=dict(
            img_path='leftImg8bit/val',
            seg_map_path='gtFine/val',
        ),
        pipeline=test_pipeline,
    ),
)
