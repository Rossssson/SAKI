# SAKI zero-shot evaluation; dataset settings preserve the benchmark protocol.
_base_ = "./base_config.py"

model = dict(
    name_path='cls_coco_stuff.txt',
    mode='csa',
)

dataset_type = 'COCOStuffDataset'
data_root = 'data/coco_stuff164k'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(4096, 448), keep_ratio=True),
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
            img_path='images/val2017',
            seg_map_path='annotations/val2017',
        ),
        pipeline=test_pipeline,
    ),
)
