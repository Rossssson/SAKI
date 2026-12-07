"""CPU regression checks for the public SAKI training path."""

import copy
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault("MKL_THREADING_LAYER", "GNU")

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from open_clip.eva_clip.model import CustomCLIP
from open_clip.transform import det_image_transform, image_transform
from training.data import get_data
from training.main import load_training_checkpoint, main
from training.params import parse_args
from training.saki import SAKI, SAKITrainingModel
from training.train import student_teacher_ensemble
from training.utils import freeze_parameters


class TinyVisualTeacher(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = SimpleNamespace(patch_size=(14, 14))

    def get_intermediate_layers(self, images, reshape=False):
        features = F.avg_pool2d(images, 14)
        return (features if reshape else features.flatten(2).transpose(1, 2),)


def tiny_model():
    return CustomCLIP(
        embed_dim=8,
        vision_cfg=dict(image_size=32, layers=2, width=16, head_width=8,
                        patch_size=16, mlp_ratio=2, eva_model_name="tiny",
                        subln=True, naiveswiglu=True, xattn=True, drop_path_rate=0.),
        text_cfg=dict(context_length=8, vocab_size=64, width=16, heads=2, layers=1),
    )


def tiny_batch(seed=0):
    generator = torch.Generator().manual_seed(seed)
    return (
        torch.randn(2, 3, 32, 32, generator=generator),
        torch.tensor([[[0., 0., 1., 1., 1.]]] * 2),
        torch.randn(2, 1, 3, 32, 32, generator=generator),
        torch.randn(2, 3, 56, 56, generator=generator),
    )


def cpu_args(mode="qq_vfm_distill"):
    args = parse_args(["--precision", "fp32", "--mode", mode])
    args.device = "cpu"
    return args


def distributed_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2)
    try:
        torch.manual_seed(7)
        args = cpu_args()
        student = freeze_parameters(tiny_model(), args)
        teacher = copy.deepcopy(student).requires_grad_(False).eval()
        model = nn.parallel.DistributedDataParallel(SAKITrainingModel(student), find_unused_parameters=True)
        optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01)
        losses, _ = model(tiny_batch(rank + 1), teacher, TinyVisualTeacher(), args)
        sum(losses.values()).backward()
        optimizer.step()
        parameters = torch.cat([p.detach().flatten() for p in student.parameters() if p.requires_grad])
        gathered = [torch.empty_like(parameters) for _ in range(2)]
        dist.all_gather(gathered, parameters)
        if rank == 0:
            torch.save(gathered, output)
    finally:
        dist.destroy_process_group()


class SAKITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_configuration_overrides_and_validation(self):
        args = parse_args(["--config", str(ROOT / "configs/saki_eva_vitb16_coco.json"), "--batch-size", "2", "--eval"])
        self.assertEqual(args.batch_size, 2)
        self.assertEqual(args.train_data, "")
        self.assertEqual(args.use_vfm, "dinov2-B")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text('{"accum_freq": 2}')
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                parse_args(["--config", str(path)])

    def test_fixed_loss_formula(self):
        objective = SAKI()
        batch = tiny_batch()
        roi = torch.tensor([[.8, .6], [.6, .8]], requires_grad=True)
        semantic_roi = torch.tensor([[.6, .8], [.8, .6]], requires_grad=True)
        targets = torch.eye(2)
        student_similarity = torch.full((2, 2, 2), .2, requires_grad=True)
        teacher_similarity = torch.full((2, 2, 2), .7)
        positive = torch.full((2, 2, 2), .3, requires_grad=True)
        negative = torch.full((2, 2, 2), -.2, requires_grad=True)
        student = SimpleNamespace(
            encode_pseudo_boxes=mock.Mock(side_effect=[(roi, None), (semantic_roi, None)]),
            encode_dense=mock.Mock(return_value=(None, None)),
        )
        teacher = SimpleNamespace(encode_image=mock.Mock(side_effect=[targets, targets.flip(0), targets]))
        semantic = ([torch.ones(1, 3, 32, 32)] * 2, [torch.tensor([[0., 0., 1., 1.]])] * 2)
        with mock.patch.object(objective, "get_semantic_aware_crops", return_value=semantic), \
             mock.patch.object(objective, "get_teacher_context_similarity", return_value=(None, teacher_similarity, 2, 2)), \
             mock.patch.object(objective, "get_student_context_similarity", return_value=student_similarity), \
             mock.patch.object(objective, "get_saki_context_similarity", return_value=(positive, negative)):
            losses, count = objective(batch, student, teacher, TinyVisualTeacher(), cpu_args())
        expected_content = .75 * ((1 - .8) + (1 - .6)) / 2 + .25 * (1 - .6)
        expected_context = .1 * (2 ** .5) * (.75 * .5 + .25 * (.7 * .72 + 1.2 * .2))
        self.assertAlmostEqual(losses["loss_content"].item(), expected_content, places=6)
        self.assertAlmostEqual(losses["loss_context"].item(), expected_context, places=6)
        self.assertEqual(count, 2)
        sum(losses.values()).backward()
        self.assertIsNotNone(roi.grad)
        self.assertIsNotNone(semantic_roi.grad)

    def test_context_shuffle_uses_regions_and_resizes_grid(self):
        objective = SAKI()
        images = torch.ones(9, 3, 32, 32)
        context = torch.randn(18, 4, 3, requires_grad=True)
        permutation = torch.arange(8, -1, -1)
        positive, negative = objective.get_saki_context_similarity(
            images, context, 3, 3, permutation, cpu_args()
        )
        self.assertEqual(positive.shape, (9, 9, 9))
        self.assertEqual(negative.shape, positive.shape)
        torch.testing.assert_close(positive.diagonal(dim1=-2, dim2=-1), torch.ones(9, 9))
        negative.sum().backward()
        self.assertTrue(torch.isfinite(context.grad).all())

    def test_empty_semantic_regions_fall_back_to_image(self):
        image = torch.zeros(2, 3, 56, 56, dtype=torch.bfloat16)
        labels = SimpleNamespace(labels=torch.zeros(2, 16, dtype=torch.long))
        with mock.patch("training.saki.KMeans") as kmeans:
            kmeans.return_value.return_value = labels
            crops, boxes = SAKI().get_semantic_aware_crops(image, TinyVisualTeacher(), cpu_args())
        self.assertEqual(crops[0].shape, (1, 3, 224, 224))
        torch.testing.assert_close(boxes[0], torch.tensor([[0., 0., 1., 1.]]))

    def test_shuffle_stays_within_source_image(self):
        crops = [torch.arange(2), torch.arange(3) + 2, torch.arange(1) + 5]
        shuffled, indices = SAKI.shuffle_and_cat(crops)
        self.assertEqual(set(indices[:2].tolist()), {0, 1})
        self.assertEqual(set(indices[2:5].tolist()), {2, 3, 4})
        torch.testing.assert_close(shuffled, torch.cat(crops)[indices])

    def test_semantic_regions_produce_aligned_crops_and_boxes(self):
        image = torch.ones(1, 3, 112, 112)
        labels = torch.zeros(1, 64, dtype=torch.long)
        labels[:, 32:] = 1
        with mock.patch("training.saki.KMeans") as kmeans:
            kmeans.return_value.return_value = SimpleNamespace(labels=labels)
            crops, boxes = SAKI().get_semantic_aware_crops(image, TinyVisualTeacher(), cpu_args())
        self.assertEqual(crops[0].shape, (2, 3, 224, 224))
        self.assertEqual(boxes[0].shape, (2, 4))
        self.assertLess(boxes[0][0, 3].item(), .5)
        self.assertEqual(boxes[0][1, 1].item(), .5)
        self.assertTrue(torch.all((boxes[0] >= 0) & (boxes[0] <= 1)))

    def test_real_eva_forward_backward_for_both_modes(self):
        for mode in ("qq_vfm_distill", "csa_vfm_distill"):
            with self.subTest(mode=mode):
                args = cpu_args(mode)
                student = freeze_parameters(tiny_model(), args)
                student.set_grad_checkpointing()
                teacher = copy.deepcopy(student).requires_grad_(False).eval()
                losses, count = SAKITrainingModel(student)(tiny_batch(), teacher, TinyVisualTeacher(), args)
                self.assertEqual(count, 2)
                self.assertEqual(set(losses), {"loss_content", "loss_context"})
                sum(losses.values()).backward()
                gradients = [p.grad for p in student.visual.parameters() if p.grad is not None]
                self.assertTrue(gradients)
                self.assertTrue(all(torch.isfinite(gradient).all() for gradient in gradients))
                self.assertTrue(all(p.grad is None for p in student.text.parameters()))
                self.assertTrue(all(p.grad is None for p in teacher.parameters()))

    def test_checkpoint_uses_raw_student_for_resume_and_ensemble_for_eval(self):
        model = nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.01)
        model(torch.ones(1, 2)).sum().backward()
        optimizer.step()
        raw = {key: value.detach().clone() for key, value in model.state_dict().items()}
        teacher = {key: value + 2 for key, value in raw.items()}
        exported = student_teacher_ensemble(raw, teacher, .7)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "checkpoint.pt"
            torch.save({"epoch": 3, "state_dict": exported, "student_state_dict": raw,
                        "optimizer": optimizer.state_dict()}, checkpoint)
            resumed = nn.Linear(2, 2)
            resumed_optimizer = torch.optim.AdamW(resumed.parameters())
            self.assertEqual(load_training_checkpoint(checkpoint, resumed, resumed_optimizer), 3)
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, raw[key])
            self.assertEqual(resumed_optimizer.param_groups[0]["lr"], .01)
            load_training_checkpoint(checkpoint, resumed, evaluation=True)
            for key, value in resumed.state_dict().items():
                torch.testing.assert_close(value, exported[key])

    def test_two_process_gradient_synchronization(self):
        with tempfile.TemporaryDirectory() as directory:
            output = str(Path(directory) / "synchronized.pt")
            mp.spawn(distributed_worker, args=(str(Path(directory) / "rendezvous"), output), nprocs=2)
            first, second = torch.load(output)
            torch.testing.assert_close(first, second, rtol=0, atol=0)

    def test_training_entrypoint_save_resume_and_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            image = np.random.default_rng(1).integers(1, 255, (64, 64, 3), dtype=np.uint8)
            Image.fromarray(image).save(directory / "sample.jpg")
            annotations = {
                "images": [{"id": 1, "file_name": "sample.jpg", "height": 64, "width": 64}],
                "annotations": [], "categories": [],
            }
            (directory / "train.json").write_text(json.dumps(annotations))
            segmentation = np.zeros((64, 64, 3), dtype=np.uint8)
            segmentation[:32, :, 0], segmentation[32:, :, 0] = 1, 2
            Image.fromarray(segmentation).save(directory / "sample.png")
            annotations["categories"] = [{"id": 1, "name": "first", "isthing": 1}, {"id": 2, "name": "second", "isthing": 0}]
            annotations["annotations"] = [{"image_id": 1, "file_name": "sample.png", "segments_info": [
                {"id": 1, "category_id": 1, "bbox": [0, 0, 64, 32], "area": 2048, "iscrowd": 0},
                {"id": 2, "category_id": 2, "bbox": [0, 32, 64, 32], "area": 2048, "iscrowd": 0},
            ]}]
            (directory / "val.json").write_text(json.dumps(annotations))
            np.save(directory / "embeddings.npy", np.eye(8, dtype=np.float32)[:2])
            arguments = ["--precision", "fp32", "--workers", "0", "--batch-size", "1", "--epochs", "1", "--warmup", "0",
                         "--det-image-size", "32", "--image-crop-size", "32", "--max-boxes", "2", "--max-split", "2", "--logs", str(directory), "--name", "run",
                         "--train-data", str(directory / "train.json"), "--train-image-root", str(directory),
                         "--val-data", str(directory / "val.json"), "--val-image-root", str(directory), "--val-segm-root", str(directory),
                         "--embed-path", str(directory / "embeddings.npy"), "--skip-first-eval", "--save-most-recent"]
            transform = [det_image_transform(32, is_train=False), image_transform(32, is_train=False, resize_longest_max=True)]
            def create_student(*args, **kwargs):
                return tiny_model(), transform, transform
            def create_teacher(*args, **kwargs):
                return tiny_model()
            with mock.patch("training.main.create_model_and_transforms", side_effect=create_student), \
                 mock.patch("training.main.create_model", side_effect=create_teacher), \
                 mock.patch("training.main.build_vfm", side_effect=lambda *a: TinyVisualTeacher()):
                main(arguments)
                checkpoint = directory / "run/checkpoints/epoch_latest.pt"
                self.assertEqual(torch.load(checkpoint)["epoch"], 1)
                main(arguments + ["--epochs", "2", "--resume", str(checkpoint)])
                saved = torch.load(checkpoint)
                self.assertEqual(saved["epoch"], 2)
                self.assertTrue(any(not torch.equal(saved["state_dict"][key], value) for key, value in saved["student_state_dict"].items()))
                with mock.patch("training.main.build_vfm", side_effect=AssertionError("Visual teacher loaded during evaluation")):
                    main(arguments + ["--eval", "--resume", str(checkpoint)])
                self.assertTrue((directory / "run/checkpoints/results.json").is_file())


if __name__ == "__main__":
    unittest.main()
