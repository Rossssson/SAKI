"""Frozen visual teachers and student parameter selection."""

from pathlib import Path

import numpy as np
import torch


def mask2box(mask):
    ys, xs = np.where(mask)
    return xs.min(), ys.min(), xs.max(), ys.max()


def build_vfm(name, checkpoint="", repo=""):
    if name.startswith("sam"):
        from segment_anything import sam_model_registry
        model_type = {"sam-B": "vit_b", "sam-L": "vit_l"}[name]
        default = {"sam-B": "sam_vit_b_01ec64.pth", "sam-L": "sam_vit_l_0b3195.pth"}[name]
        path = checkpoint or str(Path("checkpoints") / default)
        model = sam_model_registry[model_type](checkpoint=path)
    else:
        models = {
            "dinov2-B": ("facebookresearch/dinov2", "dinov2_vitb14"),
            "dinov2-L": ("facebookresearch/dinov2", "dinov2_vitl14_reg"),
            "dino-B-8": ("facebookresearch/dino", "dino_vitb8"),
            "dino-B-16": ("facebookresearch/dino", "dino_vitb16"),
        }
        repository, model_name = models[name]
        model = torch.hub.load(
            repo or repository, model_name,
            source="local" if repo else "github", pretrained=not bool(checkpoint),
        )
        if checkpoint:
            state = torch.load(checkpoint, map_location="cpu")
            state = state.get("state_dict", state)
            model.load_state_dict(state)
        if name == "dinov2-B" and getattr(model, "num_register_tokens", 0):
            raise ValueError("dinov2-B requires the backbone without register tokens.")
    model.requires_grad_(False)
    return model.eval()


def freeze_parameters(model, args):
    # Text features and the contrastive temperature stay fixed during distillation.
    for name, parameter in model.named_parameters():
        if not name.startswith("visual."):
            parameter.requires_grad = False
    final_block = len(model.visual.blocks) - 1
    prefix = f"visual.blocks.{final_block}."
    for name, parameter in model.named_parameters():
        if name.startswith(prefix + "norm2.") or name.startswith(prefix + "mlp."):
            parameter.requires_grad = False
        if args.mode == "qq_vfm_distill" and name == prefix + "attn.k_proj.weight":
            parameter.requires_grad = False
    return model
