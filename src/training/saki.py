import math

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch_kmeans import KMeans

from open_clip.transform import ResizeLongest


class SAKI(nn.Module):


    def forward(self, batch, student, teacher, vfm_model, args):
        images, boxes, crops, proxy_images = batch
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(
            args.precision, torch.float32
        )
        images, boxes, crops, proxy_images = [
            tensor.to(args.device, dtype=dtype, non_blocking=True)
            for tensor in (images, boxes, crops, proxy_images)
        ]
        permutation = torch.randperm(crops.shape[1], device=crops.device)
        shuffled_boxes, shuffled_crops = boxes[:, permutation], crops[:, permutation]
        semantic_crops, semantic_boxes = self.get_semantic_aware_crops(
            proxy_images, vfm_model, args
        )
        _, semantic_permutation = self.shuffle_and_cat(semantic_crops)
        semantic_crops = torch.cat(semantic_crops).to(
            args.device, dtype=dtype, non_blocking=True
        )
        semantic_boxes = [box.to(args.device, dtype=dtype) for box in semantic_boxes]
        semantic_permutation = semantic_permutation.to(args.device)
        rois = [box[box[:, -1] > 0.5, :4] for box in boxes]
        crops = torch.cat([crop[box[:, -1] > 0.5] for box, crop in zip(boxes, crops)])
        shuffled_crops = torch.cat([
            crop[box[:, -1] > 0.5] for box, crop in zip(shuffled_boxes, shuffled_crops)
        ])

        roi_features, context = student.encode_pseudo_boxes(
            images, rois, normalize=True, mode=args.mode
        )
        semantic_roi_features, _ = student.encode_pseudo_boxes(
            images, semantic_boxes, normalize=True, mode=args.mode
        )
        _, semantic_context = student.encode_dense(
            semantic_crops, normalize=True, mode=args.mode
        )
        with torch.no_grad():
            teacher_features = teacher.encode_image(crops, normalize=True)
            shuffled_features = teacher.encode_image(shuffled_crops, normalize=True)
            semantic_features = teacher.encode_image(semantic_crops, normalize=True)
            _, teacher_similarity, height, width = self.get_teacher_context_similarity(
                vfm_model, proxy_images, args
            )
            # Keep a 14 x 14 semantic teacher grid for a patch-14 teacher.
            patch_size = self._patch_size(vfm_model, args)
            resized_crops = F.interpolate(
                semantic_crops, size=(14 * patch_size, 14 * patch_size),
                mode="bilinear", align_corners=False,
            )
            _, semantic_similarity, semantic_height, semantic_width = (
                self.get_teacher_context_similarity(vfm_model, resized_crops, args)
            )

        student_similarity = self.get_student_context_similarity(
            images, context, height, width, args
        )
        positive_similarity, negative_similarity = self.get_saki_context_similarity(
            semantic_crops, semantic_context, semantic_height, semantic_width,
            semantic_permutation, args,
        )
        context_loss = (teacher_similarity - student_similarity).norm(p=2, dim=-1).mean()
        positive_loss = self.compute_saki_context_loss(
            positive_similarity, semantic_similarity, bias=-0.02
        ).norm(p=2, dim=-1).mean()
        negative_loss = self.compute_saki_context_loss(
            negative_similarity, semantic_similarity, bias=0.50
        ).norm(p=2, dim=-1).mean()
        context_loss = 0.75 * context_loss + 0.25 * (positive_loss + negative_loss)

        content_loss = 1.0 - (roi_features * teacher_features).sum(-1).mean()
        shuffled_loss = 1.0 - (roi_features * shuffled_features).sum(-1).mean()
        semantic_loss = 1.0 - (semantic_roi_features * semantic_features).sum(-1).mean()
        content_loss = 0.75 * (content_loss + shuffled_loss) / 2.0 + 0.25 * semantic_loss
        return {
            "loss_context": context_loss * args.loss_context_weight,
            "loss_content": content_loss * args.loss_content_weight,
        }, len(images)

    @staticmethod
    def _patch_size(model, args):
        if args.use_vfm.startswith("sam"):
            return 16
        size = model.patch_embed.patch_size
        return size[0] if isinstance(size, (tuple, list)) else size

    @torch.no_grad()
    def _teacher_feature_map(self, model, images, args):
        if args.use_vfm.startswith("sam"):
            size = model.image_encoder.img_size
            images = F.interpolate(images, size=(size, size), mode="bilinear", align_corners=False)
            return model.image_encoder(images)
        if args.use_vfm.startswith("dinov2"):
            return model.get_intermediate_layers(images, reshape=True)[0]
        if args.use_vfm.startswith("dino"):
            tokens = model.get_intermediate_layers(images)[0][:, 1:]
            patch_size = self._patch_size(model, args)
            height, width = images.shape[-2] // patch_size, images.shape[-1] // patch_size
            return tokens.transpose(1, 2).reshape(len(images), -1, height, width)
        raise ValueError(f"Unsupported visual teacher: {args.use_vfm}")

    def get_teacher_context_similarity(self, vfm_model, proxy_image, args):
        features = self._teacher_feature_map(vfm_model, proxy_image, args)
        height, width = features.shape[-2:]
        features = F.normalize(features.flatten(2), dim=1)
        similarity = torch.einsum("bcm,bcn->bmn", features, features)
        return features, similarity, height, width

    @staticmethod
    def _context_features(context, batch_size, height, width):
        # EVA returns [batch * heads, patches, head_dim].
        patches = context.shape[1]
        context = context.transpose(0, 1).contiguous().view(patches, batch_size, -1).transpose(0, 1)
        side = math.isqrt(patches)
        if side * side != patches:
            raise ValueError(f"Expected a square context grid, got {patches} patches.")
        if (side, side) != (height, width):
            context = context.transpose(1, 2).reshape(batch_size, -1, side, side)
            context = F.interpolate(context, size=(height, width), mode="bilinear", align_corners=False)
            context = context.flatten(2).transpose(1, 2)
        return F.normalize(context, dim=-1).transpose(1, 2)

    def _context_components(self, images, context, height, width, args):
        if args.mode == "qq_vfm_distill":
            components = (context,)
        elif args.mode == "csa_vfm_distill":
            components = context
        else:
            raise ValueError(f"Unsupported SAKI training mode: {args.mode}")
        return [self._context_features(part, len(images), height, width) for part in components]

    def get_student_context_similarity(self, images, context, teacher_h, teacher_w, args):
        components = self._context_components(images, context, teacher_h, teacher_w, args)
        return sum(torch.einsum("bcm,bcn->bmn", part, part) for part in components) / len(components)

    def get_saki_context_similarity(self, images, context, teacher_h, teacher_w, shuffle_indices, args):
        components = self._context_components(images, context, teacher_h, teacher_w, args)
        positive = sum(torch.einsum("bcm,bcn->bmn", part, part) for part in components)
        negative = sum(
            torch.einsum("bcm,bcn->bmn", part, part[shuffle_indices]) for part in components
        )
        return positive / len(components), negative / len(components)

    @staticmethod
    def compute_saki_context_loss(student_context_similarity, teacher_context_similarity, bias):
        return (1 - student_context_similarity) * (teacher_context_similarity - bias)

    @torch.no_grad()
    def get_semantic_aware_crops(self, image, vfm_model, args):
        crop_transform = ResizeLongest(224, fill=0)
        features = self._teacher_feature_map(vfm_model, image, args)
        batch_size, _, height, width = features.shape
        tokens = features.flatten(2).transpose(1, 2).contiguous().float()
        num_clusters = min(8, height * width - 1)
        if num_clusters < 2:
            labels = np.zeros((batch_size, height, width), dtype=np.int64)
            num_clusters = 1
        else:
            clusters = KMeans(n_clusters=num_clusters, verbose=False)(tokens)
            labels = clusters.labels.reshape(batch_size, height, width).cpu().numpy()
        image_height, image_width = image.shape[-2:]
        pixels = image.detach().float().cpu().numpy().transpose(0, 2, 3, 1)
        semantic_crops, semantic_boxes = [], []
        for batch_index in range(batch_size):
            masks, seen = [], set()
            for cluster_id in range(num_clusters):
                mask = (labels[batch_index] == cluster_id).astype(np.uint8)
                count, connected = cv2.connectedComponents(mask)
                rectangle_mask = np.zeros_like(mask)
                for component in range(1, count):
                    ys, xs = np.where(connected == component)
                    if len(xs):
                        rectangle_mask[ys.min():ys.max() + 1, xs.min():xs.max() + 1] = 1
                key = rectangle_mask.tobytes()
                if rectangle_mask.any() and key not in seen:
                    masks.append(rectangle_mask)
                    seen.add(key)

            crops, boxes = [], []
            for mask in masks:
                mask = cv2.resize(mask, (image_width, image_height), interpolation=cv2.INTER_NEAREST)
                crop = pixels[batch_index] * mask[..., None]
                count, connected = cv2.connectedComponents((crop.sum(axis=2) != 0).astype(np.uint8))
                for component in range(1, count):
                    ys, xs = np.where(connected == component)
                    if not len(xs):
                        continue
                    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
                    region = crop[y0:y1 + 1, x0:x1 + 1]
                    region_mask = connected[y0:y1 + 1, x0:x1 + 1] == component
                    region = region * region_mask[..., None]
                    if region.sum() == 0 or region.shape[0] * region.shape[1] < 3600 or min(region.shape[:2]) < 50:
                        continue
                    crops.append(crop_transform(torch.from_numpy(region).permute(2, 0, 1)))
                    boxes.append(torch.tensor([x0 / image_width, y0 / image_height, x1 / image_width, y1 / image_height]))
            if not crops:
                crops = [crop_transform(image[batch_index].detach().float().cpu())]
                boxes = [torch.tensor([0., 0., 1., 1.])]
            semantic_crops.append(torch.stack(crops))
            semantic_boxes.append(torch.stack(boxes))
        return semantic_crops, semantic_boxes

    @staticmethod
    def shuffle_and_cat(crops_list):
        shuffled, indices, offset = [], [], 0
        for crops in crops_list:
            permutation = torch.randperm(len(crops), device=crops.device)
            shuffled.append(crops[permutation])
            indices.append(permutation + offset)
            offset += len(crops)
        return torch.cat(shuffled), torch.cat(indices)


class SAKITrainingModel(nn.Module):
    """Keep every differentiable student call inside the DDP forward pass."""

    def __init__(self, student):
        super().__init__()
        self.student = student
        self.objective = SAKI()

    def forward(self, batch, teacher, vfm_model, args):
        return self.objective(batch, self.student, teacher, vfm_model, args)
