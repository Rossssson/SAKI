"""Generate SAKI category embeddings using the training prompt ensemble.

Prompt templates adapted from ViLD.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from tqdm import tqdm
import open_clip

def article(name):
  return 'an' if name[0] in 'aeiou' else 'a'


def processed_name(name, rm_dot=False):
  # _ for lvis
  # / for obj365
  res = name.replace('_', ' ').replace('/', ' or ').lower()
  if rm_dot:
    res = res.rstrip('.')
  return res


multiple_templates = [
    'There is {article} {} in the scene.',
    'There is the {} in the scene.',
    'a photo of {article} {} in the scene.',
    'a photo of the {} in the scene.',
    'a photo of one {} in the scene.',


    'itap of {article} {}.',
    'itap of my {}.',  # itap: I took a picture of
    'itap of the {}.',
    'a photo of {article} {}.',
    'a photo of my {}.',
    'a photo of the {}.',
    'a photo of one {}.',
    'a photo of many {}.',

    'a good photo of {article} {}.',
    'a good photo of the {}.',
    'a bad photo of {article} {}.',
    'a bad photo of the {}.',
    'a photo of a nice {}.',
    'a photo of the nice {}.',
    'a photo of a cool {}.',
    'a photo of the cool {}.',
    'a photo of a weird {}.',
    'a photo of the weird {}.',

    'a photo of a small {}.',
    'a photo of the small {}.',
    'a photo of a large {}.',
    'a photo of the large {}.',

    'a photo of a clean {}.',
    'a photo of the clean {}.',
    'a photo of a dirty {}.',
    'a photo of the dirty {}.',

    'a bright photo of {article} {}.',
    'a bright photo of the {}.',
    'a dark photo of {article} {}.',
    'a dark photo of the {}.',

    'a photo of a hard to see {}.',
    'a photo of the hard to see {}.',
    'a low resolution photo of {article} {}.',
    'a low resolution photo of the {}.',
    'a cropped photo of {article} {}.',
    'a cropped photo of the {}.',
    'a close-up photo of {article} {}.',
    'a close-up photo of the {}.',
    'a jpeg corrupted photo of {article} {}.',
    'a jpeg corrupted photo of the {}.',
    'a blurry photo of {article} {}.',
    'a blurry photo of the {}.',
    'a pixelated photo of {article} {}.',
    'a pixelated photo of the {}.',

    'a black and white photo of the {}.',
    'a black and white photo of {article} {}.',

    'a plastic {}.',
    'the plastic {}.',

    'a toy {}.',
    'the toy {}.',
    'a plushie {}.',
    'the plushie {}.',
    'a cartoon {}.',
    'the cartoon {}.',

    'an embroidered {}.',
    'the embroidered {}.',

    'a painting of the {}.',
    'a painting of a {}.',
]


@torch.no_grad()
def build_text_embeddings(categories, model, tokenizer, device):
    embeddings = []
    model.eval()
    for category in tqdm(categories):
        texts = [template.format(processed_name(category, rm_dot=True), article=article(category))
                 for template in multiple_templates]
        texts = ["This is " + text if text.startswith(("a", "the")) else text for text in texts]
        tokens = tokenizer(texts).to(device)
        features = F.normalize(model.encode_text(tokens).float(), dim=-1)
        embeddings.append(F.normalize(features.mean(dim=0), dim=0))
    return torch.stack(embeddings)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="EVA02-CLIP-B-16")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--ann", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args(argv)
    model = open_clip.create_model(args.model, pretrained="eva", cache_dir=args.checkpoint,
                                   device=args.device)
    tokenizer = open_clip.get_tokenizer(args.model)
    with args.ann.open(encoding="utf-8") as handle:
        annotations = json.load(handle)
    categories = [category["name"] for category in sorted(annotations["categories"], key=lambda item: item["id"])]
    embeddings = build_text_embeddings(categories, model, tokenizer, args.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, embeddings.cpu().numpy())


if __name__ == "__main__":
    main()
