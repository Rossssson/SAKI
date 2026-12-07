"""Precision contexts shared by training and validation."""

from contextlib import nullcontext

import torch


def get_autocast(precision):
    if precision == "amp":
        return lambda: torch.autocast("cuda", dtype=torch.float16)
    if precision in {"amp_bf16", "amp_bfloat16", "bf16"}:
        return lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext
