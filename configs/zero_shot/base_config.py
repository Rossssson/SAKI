"""Shared SAKI zero-shot semantic segmentation evaluation settings."""

custom_imports = dict(imports=['evaluation.datasets', 'evaluation.segmentor'], allow_failed_imports=False)
model = dict(
    type='SAKISegmentation',
    clip_type='EVA02-CLIP-B-16',
    checkpoint='checkpoints/SAKI_eva_vitb16.pt',
    pretrained='eva',
    mode='csa',
    precision='fp32',
    slide_stride=112,
    slide_crop=336,
    prob_thd=0.0,
    logit_scale=40,
)
test_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU'])
default_scope = 'mmseg'
env_cfg = dict(
    cudnn_benchmark=True,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'),
)
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
test_cfg = dict(type='TestLoop')
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=50, log_metric_by_epoch=False),
)
