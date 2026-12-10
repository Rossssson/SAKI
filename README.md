<div align="center">

# <img src="assets/saki-icon.png" alt="" width="36" height="36"> SAKI: Semantic-Aware Mask Distillation for Open-Vocabulary Dense Perception


[![Paper on arXiv](https://img.shields.io/badge/Paper-arXiv-red?style=flat-square&labelColor=444444)](https://arxiv.org/abs/2612.06766)
[![ModelZoo on Hugging Face](https://img.shields.io/badge/ModelZoo-Hugging%20Face-FFD21E?style=flat-square&labelColor=444444)](https://huggingface.co/rosssssson/SAKI)
[![AAAI Poster](https://img.shields.io/badge/Poster-AAAI-14532D?style=flat-square&labelColor=444444)](https://github.com/Kimsure/SAKI)

✨ **AAAI 2027** ✨

**Ruosen Liao<sup>1,2∗</sup> · Shuo Jin<sup>1,2∗</sup> · Siyue Yu<sup>1</sup> · Bingfeng Zhang<sup>3</sup> · Jimin Xiao<sup>1†</sup>**

<sup>1</sup> Xi’an Jiaotong-Liverpool University<br>
<sup>2</sup> University of Liverpool<br>
<sup>3</sup> China University of Petroleum

∗ Equal contribution · † Corresponding author

</div>

**SAKI** fine-tunes the CLIP image encoder without manual labels for open-vocabulary semantic segmentation and object detection. This repository provides the official implementation.

- 🚀 **Semantic-aware masks** from a vision foundation model define the object regions used for distillation.
- 🔍 **Insight:** **Intra-region distillation** uses features from both CLIP and the vision foundation model to keep representations consistent within each object. **Region-wise relational distillation** reinforces similarity within regions and separation across regions.
- 📈 **State-of-the-art performance**: outperforms prior methods without post-processing, including zero-shot and downstream integration settings.

[![Overview of the SAKI distillation framework](assets/fig_pipeline.png)](assets/fig_pipeline.png)

## Abstract
Open-vocabulary dense perception tasks, including semantic segmentation and object detection, have been advanced by the success of vision-language models like CLIP. A prominent strategy to enhance fine-grained visual representations in this context is to apply self-distillation to the CLIP image encoder. However, existing self-distillation approaches often rely on randomly cropped regions to fine-tune the backbone model, which disrupts the object-centric semantic structure. This limitation weakens the model's ability to preserve consistent object semantics and thereby constrains its performance on dense perception tasks. In this paper, we address this limitation by introducing $\textcolor{#7799CC}{\textbf{S}}\text{emantic-}\textcolor{#7799CC}{\textbf{A}}\text{ware}$ $\text{mas}\textcolor{#7799CC}{\textbf{K}}$ $\text{d}\textcolor{#7799CC}{\textbf{I}}\text{stillation}$ ($\textcolor{#7799CC}{\text{SAKI}}$), an unsupervised framework to fine-tune the CLIP image encoder with explicit object-level semantic optimization. Our approach leverages a vision foundation model (VFM) to generate semantic-aware region masks, which optimizes the dense features for object consistency through intra-region distillation from both CLIP and VFM representations. Moreover, a region-wise relational distillation is introduced to enforce semantic coherence within regions and clear separation across them, yielding dense visual representations with well-structured object-level semantics. Extensive experiments demonstrate that SAKI achieves new state-of-the-art performance across multiple open-vocabulary dense perception tasks. 

## Installation

Use Python 3.9–3.11 with a CUDA-capable PyTorch installation for training:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

The dependency file pins PyTorch 2.1.1 and torchvision 0.16.1. Optional
`pip install -e '.[accelerate]'` installs the matching xformers extension.

The customized `open_clip` package is included in this repository and must be
imported from this checkout. For execution without installation, set
`PYTHONPATH="$PWD/src"`; the supplied shell scripts do this automatically.

## Data and pretrained weights

Prepare COCO 2017 images, instance annotations, and panoptic validation labels:

```text
data/coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    ├── panoptic_val2017.json
    └── panoptic_val2017/
```

Place the corresponding EVA-CLIP pretrained checkpoint in `checkpoints/`:

| Backbone | Checkpoint path | Category embeddings |
| --- | --- | --- |
| EVA02-CLIP-B-16 | `checkpoints/EVA02_CLIP_B_psz16_s8B.pt` | `metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTB16.npy` |
| EVA02-CLIP-L-14-336 | `checkpoints/EVA02_CLIP_L_336_psz14_s6B.pt` | `metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTL14x336.npy` |

Both category embedding files are included. Their rows follow ascending COCO
panoptic category IDs. Regenerate them with the included tool when changing
the language teacher or category vocabulary:

```bash
python tools/generate_text_embeddings.py \
  --model EVA02-CLIP-B-16 \
  --checkpoint checkpoints/EVA02_CLIP_B_psz16_s8B.pt \
  --ann data/coco/annotations/panoptic_val2017.json \
  --output metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTB16.npy
```

Download pretrained weights from the EVA-CLIP model release for the selected
backbone. The default visual teachers are loaded through PyTorch Hub on first
use: `dinov2-B` selects `dinov2_vitb14` without register tokens, and `dinov2-L`
selects `dinov2_vitl14_reg`. Offline training accepts `--vfm-repo` and
`--vfm-checkpoint` pointing to a local repository and its matching state dict.
The other supported visual teachers are `dino-B-8`, `dino-B-16`, `sam-B`, and
`sam-L`; SAM requires its checkpoint under `--vfm-checkpoint` or the default
`checkpoints/` filename.

## Training

Run the standard four-GPU configurations:

```bash
bash scripts/train_saki_eva_vitb16_coco.sh
bash scripts/train_saki_eva_vitl14_336_coco.sh
```

Paths, GPU count, and launch settings can be supplied through environment
variables. Additional arguments override the configuration:

```bash
DATA_ROOT=/path/to/coco \
CLIP_CHECKPOINT=/path/to/EVA02_CLIP_B_psz16_s8B.pt \
NPROC_PER_NODE=4 \
bash scripts/train_saki_eva_vitb16_coco.sh --name SAKI_run --use-tensorboard
```

The launcher also accepts `VFM_REPO`, `VFM_CHECKPOINT`, `NNODES`, `NODE_RANK`,
`MASTER_ADDR`, and `MASTER_PORT`. Launch a single process directly with:

```bash
python -m training.main --config configs/saki_eva_vitb16_coco.json
```


The B/16 launch uses total batch size 16 across four GPUs. Scale the learning
rate with the total batch size when changing GPU count. JSON configuration
keys match the command-line option names with underscores. Command-line values
take precedence. Use `python -m training.main --help` for all options.


## Checkpoints and evaluation

### Official released weights

The official **SAKI_eva_vitb16** checkpoint is hosted on
[Hugging Face](https://huggingface.co/rosssssson/SAKI).

| Model | Backbone | Download |
| --- | --- | --- |
| SAKI_eva_vitb16 | EVA02-CLIP-B-16 | [SAKI_eva_vitb16.pt](https://huggingface.co/rosssssson/SAKI/resolve/main/SAKI_eva_vitb16.pt) |

Download it to the default evaluation checkpoint path:

```python
from huggingface_hub import hf_hub_download

hf_hub_download(
    repo_id="rosssssson/SAKI",
    filename="SAKI_eva_vitb16.pt",
    local_dir="checkpoints",
)
```

### Zero-shot semantic segmentation evaluation

Install the optional evaluation dependencies:

```bash
pip install -e '.[evaluation]'
```

Evaluation uses MMSegmentation 1.2.2, MMEngine 0.10.4, MMCV 2.1.0, and
MMDetection 3.3.0. Install an MMCV 2.1.0 build matching your PyTorch and CUDA
versions before this command when using prebuilt CUDA extensions.

Benchmark configurations and their category vocabularies are provided
under `configs/zero_shot/`:

| Benchmark | Configuration | Default dataset root |
| --- | --- | --- |
| PASCAL VOC, 20 foreground classes | `cfg_voc20.py` | `data/VOCdevkit/VOC2012` |
| PASCAL VOC, 21 classes | `cfg_voc21.py` | `data/VOCdevkit/VOC2012` |
| PASCAL Context, 59 foreground classes | `cfg_context59.py` | `data/VOCdevkit/VOC2010` |
| PASCAL Context, 60 classes | `cfg_context60.py` | `data/VOCdevkit/VOC2010` |
| COCO-Object, 80 objects plus background | `cfg_coco_object.py` | `data/coco_obj` |
| COCO-Stuff164k, 171 classes | `cfg_coco_stuff164k.py` | `data/coco_stuff164k` |
| Cityscapes, 19 classes | `cfg_city_scapes.py` | `data/cityscapes` |
| ADE20K, 150 classes | `cfg_ade20k.py` | `data/ADEChallengeData2016` |

Use the MMSegmentation dataset layouts specified by each configuration.
VOC uses `JPEGImages`, `SegmentationClass`, and
`ImageSets/Segmentation/val.txt`; Context uses `JPEGImages`,
`SegmentationClassContext`, and `ImageSets/SegmentationContext/val.txt`.
COCO datasets use `images/val2017` and `annotations/val2017`; COCO-Object
annotations must use the suffix `_instanceTrainIds.png`, background ID 0, and
object IDs 1–80. Cityscapes uses `leftImg8bit/val` and `gtFine/val` with train-ID
annotations. ADE20K uses `images/validation` and `annotations/validation`.
VOC20 and Context59 ignore background and shift foreground labels down by one;
ADE20K also reduces its zero label. These mappings are included in the configs
and dataset adapters.

Evaluate the official released checkpoint:

```bash
CUDA_VISIBLE_DEVICES=0 python eval.py \
  --config configs/zero_shot/cfg_voc21.py \
  --checkpoint checkpoints/SAKI_eva_vitb16.pt \
  --data-root /path/to/VOCdevkit/VOC2012 \
  --mode csa \
  --work-dir logs/zero_shot/voc21
```

Evaluation defaults to FP32; `--precision amp` or `--precision amp_bf16` enables
mixed precision on CUDA. The default sliding crop/stride are 336/112 and the logit scale is 40.
Override individual settings with `--cfg-options`, for example:

```bash
python eval.py --config configs/zero_shot/cfg_ade20k.py \
  --checkpoint checkpoints/SAKI_eva_vitb16.pt --mode csa \
  --cfg-options model.slide_crop=448 model.slide_stride=112
```

The shell launcher sets `PYTHONPATH` automatically and accepts `CHECKPOINT`,
`DATA_ROOT`, and `PYTHON_BIN` environment variables:

```bash
CHECKPOINT=checkpoints/SAKI_eva_vitb16.pt DATA_ROOT=/path/to/VOCdevkit/VOC2012 \
bash scripts/eval_saki.sh configs/zero_shot/cfg_voc21.py --mode csa
```

After setting the dataset roots in the configs, evaluate all eight benchmarks:

```bash
CUDA_VISIBLE_DEVICES=0 python eval_all.py \
  --checkpoint checkpoints/SAKI_eva_vitb16.pt --mode csa \
  --work-dir logs/zero_shot
```

Use `--datasets voc20 voc21` to select a subset. Each benchmark runs in a
separate process and writes its own `results.json`, appended `results.txt`,
and `results.xlsx` under its work directory. `--results-file` overrides the
Excel path for a single evaluation. Installed command aliases `saki-eval` and
`saki-eval-all` accept the same arguments. For multi-GPU evaluation, launch
`python -m torch.distributed.run --nproc_per_node=4 eval.py ... --launcher pytorch`.

## Citation

If you find this work useful, please cite:

```bibtex
@misc{liao2026sakisemanticawaremaskdistillation,
  title={{SAKI}: Semantic-Aware Mask Distillation for Open-Vocabulary Dense Perception},
  author={Ruosen Liao and Shuo Jin and Siyue Yu and Bingfeng Zhang and Jimin Xiao},
  year={2026},
  eprint={2612.06766},
  archivePrefix={arXiv},
  primaryClass={cs.CV},
  url={https://arxiv.org/abs/2612.06766}
}
```

## License

See [`LICENSE`](LICENSE) for SAKI and
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for bundled components.
