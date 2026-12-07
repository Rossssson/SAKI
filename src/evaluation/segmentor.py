from contextlib import nullcontext

import torch
from torch.nn import functional as F
from mmengine.structures import PixelData
from mmseg.models.data_preprocessor import SegDataPreProcessor
from mmseg.models.segmentors import BaseSegmentor
from mmseg.registry import MODELS
from mmseg.structures import SegDataSample

from open_clip import create_model, get_tokenizer, load_checkpoint
from evaluation.prompts import openai_imagenet_template


def get_cls_idx(path):
    """Read one class per line, with semicolon-separated query synonyms."""
    words, indices = [], []
    with open(path, encoding="utf-8") as handle:
        for class_index, line in enumerate(handle):
            synonyms = [word.strip() for word in line.split(";") if word.strip()]
            if not synonyms:
                raise ValueError(f"Empty class at line {class_index + 1} in {path}")
            words.extend(synonyms)
            indices.extend([class_index] * len(synonyms))
    if not words:
        raise ValueError(f"No class names in {path}")
    return words, indices


@MODELS.register_module()
class SAKISegmentation(BaseSegmentor):
    def __init__(self, clip_type, name_path, checkpoint, mode="csa", pretrained="eva",
                 device=None, precision="fp32", prob_thd=0., logit_scale=40.,
                 slide_stride=112, slide_crop=336):
        super().__init__(data_preprocessor=SegDataPreProcessor(
            mean=[122.771, 116.746, 104.094],
            std=[68.501, 66.632, 70.323], bgr_to_rgb=True,
        ))
        mode = {"qq_vfm_distill": "qq", "csa_vfm_distill": "csa"}.get(mode, mode)
        if mode not in {"qq", "csa", "kk", "vv", "all", "vanilla", "maskclip"}:
            raise ValueError(f"Unsupported inference mode: {mode}")
        if precision not in {"fp32", "amp", "amp_bf16", "bf16"}:
            raise ValueError(f"Unsupported inference precision: {precision}")
        if not 0 <= prob_thd <= 1 or logit_scale <= 0:
            raise ValueError("prob_thd must be in [0, 1] and logit_scale must be positive.")
        if slide_crop > 0 and not 0 < slide_stride <= slide_crop:
            raise ValueError("slide_stride must be positive and no larger than slide_crop.")
        if not checkpoint:
            raise ValueError("Provide a SAKI checkpoint with --checkpoint or model.checkpoint.")
        device = torch.device(device or (f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"))
        # EVA's factory accepts the exported training checkpoint directly.
        self.clip = create_model(
            clip_type, pretrained=pretrained, precision="fp32", device=device,
            output_dict=True, cache_dir=str(checkpoint) if pretrained == "eva" else None,
        )
        if pretrained != "eva":
            load_checkpoint(self.clip, str(checkpoint))
        # MMSeg's distributed wrapper requires parameters with requires_grad=True;
        # every inference path below runs under no_grad and never updates weights.
        self.clip.eval()
        self.tokenizer = get_tokenizer(clip_type)
        self.mode, self.precision = mode, precision
        self.logit_scale, self.prob_thd = logit_scale, prob_thd
        self.slide_stride, self.slide_crop = slide_stride, slide_crop
        # The segmentation protocol scales Q-Q/K-K scores by head_dim**-0.5.
        # This attribute is local to this frozen evaluation model.
        self.clip.visual.blocks[-1].attn.dense_attention_scale = self.clip.visual.blocks[-1].attn.scale
        patch_size = self.clip.visual.patch_embed.patch_size
        self.patch_size = patch_size[0] if isinstance(patch_size, (tuple, list)) else patch_size
        words, query_indices = get_cls_idx(name_path)
        self.num_queries, self.num_classes = len(words), max(query_indices) + 1
        self.register_buffer("query_idx", torch.tensor(query_indices, dtype=torch.long, device=device))
        self.query_groups = [[index for index, class_id in enumerate(query_indices) if class_id == class_index]
                             for class_index in range(self.num_classes)]
        query_features = []
        with torch.no_grad():
            for word in words:
                tokens = self.tokenizer([template(word) for template in openai_imagenet_template]).to(device)
                with self._autocast(device):
                    features = self.clip.encode_text(tokens)
                features = F.normalize(features.float(), dim=-1)
                query_features.append(F.normalize(features.mean(dim=0), dim=0))
        self.register_buffer("query_features", torch.stack(query_features))

    def _autocast(self, device):
        if device.type == "cuda" and self.precision != "fp32":
            dtype = torch.float16 if self.precision == "amp" else torch.bfloat16
            return torch.autocast("cuda", dtype=dtype)
        return nullcontext()

    @staticmethod
    def compute_padsize(height, width, patch_size):
        # EVA's rotary positional grid is square. Pad small/rectangular edge crops
        # to a square patch grid and remove this padding from the pixel logits.
        size = (max(height, width) + patch_size - 1) // patch_size * patch_size
        horizontal, vertical = size - width, size - height
        left, top = horizontal // 2, vertical // 2
        return left, horizontal - left, top, vertical - top

    @torch.no_grad()
    def forward_feature(self, images, logit_size=None):
        height, width = images.shape[-2:]
        padding = self.compute_padsize(height, width, self.patch_size)
        padded = F.pad(images, padding) if any(padding) else images
        with self._autocast(images.device):
            features = self.clip.encode_dense(padded, normalize=True, keep_shape=True, mode=self.mode)
        logits = torch.einsum("bchw,qc->bqhw", features.float(), self.query_features.float())
        logits = F.interpolate(logits, size=padded.shape[-2:], mode="bilinear", align_corners=False)
        left, _, top, _ = padding
        logits = logits[:, :, top:top + height, left:left + width]
        if logit_size is not None and tuple(logit_size) != (height, width):
            logits = F.interpolate(logits, size=logit_size, mode="bilinear", align_corners=False)
        return logits

    @torch.no_grad()
    def forward_slide(self, images, img_metas, stride=None, crop_size=None):
        stride = self.slide_stride if stride is None else stride
        crop_size = self.slide_crop if crop_size is None else crop_size
        height, width = images.shape[-2:]
        predictions = images.new_zeros((len(images), self.num_queries, height, width), dtype=torch.float32)
        counts = images.new_zeros((len(images), 1, height, width), dtype=torch.float32)
        rows = max(height - crop_size + stride - 1, 0) // stride + 1
        columns = max(width - crop_size + stride - 1, 0) // stride + 1
        for row in range(rows):
            for column in range(columns):
                bottom, right = min(row * stride + crop_size, height), min(column * stride + crop_size, width)
                top, left = max(bottom - crop_size, 0), max(right - crop_size, 0)
                logits = self.forward_feature(images[:, :, top:bottom, left:right])
                predictions[:, :, top:bottom, left:right] += logits
                counts[:, :, top:bottom, left:right] += 1
        if not torch.all(counts > 0):
            raise RuntimeError("Sliding windows did not cover every input pixel.")
        predictions = predictions / counts
        original_size = img_metas[0]["ori_shape"][:2]
        return F.interpolate(predictions, size=original_size, mode="bilinear", align_corners=False)

    def inference(self, images, batch_img_metas):
        if self.slide_crop > 0:
            return self.forward_slide(images, batch_img_metas)
        return self.forward_feature(images, batch_img_metas[0]["ori_shape"][:2])

    @torch.no_grad()
    def predict(self, inputs, data_samples=None):
        if data_samples is None:
            data_samples = [SegDataSample(metainfo={"ori_shape": inputs.shape[-2:]}) for _ in inputs]
        results = []
        for index, sample in enumerate(data_samples):
            metadata = sample.metainfo
            image = inputs[index:index + 1]
            left, right, top, bottom = metadata.get("img_padding_size", metadata.get("padding_size", (0, 0, 0, 0)))
            image = image[:, :, top:image.shape[-2] - bottom, left:image.shape[-1] - right]
            logits = self.inference(image, [metadata])
            results.extend(self.postprocess_result(logits, [sample]))
        return results

    def postprocess_result(self, seg_logits, data_samples=None):
        if data_samples is None:
            data_samples = [SegDataSample() for _ in seg_logits]
        for logits, sample in zip(seg_logits, data_samples):
            probabilities = (logits.float() * self.logit_scale).softmax(dim=0)
            if self.num_queries != self.num_classes:
                probabilities = torch.stack([probabilities[group].amax(dim=0) for group in self.query_groups])
            confidence, prediction = probabilities.max(dim=0, keepdim=True)
            prediction[confidence < self.prob_thd] = 0
            sample.set_data(dict(seg_logits=PixelData(data=probabilities), pred_sem_seg=PixelData(data=prediction)))
        return data_samples

    def extract_feat(self, inputs):
        return self.clip.encode_dense(inputs, normalize=True, keep_shape=True, mode=self.mode)

    def encode_decode(self, inputs, batch_img_metas):
        return self.forward_feature(inputs)

    def _forward(self, inputs, data_samples=None):
        return self.forward_feature(inputs)

    def loss(self, inputs, data_samples):
        raise RuntimeError("SAKISegmentation provides evaluation only; train with training.main.")
