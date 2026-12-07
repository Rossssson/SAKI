"""Regression checks for SAKI zero-shot semantic segmentation evaluation."""

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

os.environ.setdefault('MKL_THREADING_LAYER', 'GNU')

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from PIL import Image
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from evaluation.eval import config_overrides, main, parse_args, prepare_config
from evaluation.eval_all import main as evaluate_all

HAS_EVALUATION = all(importlib.util.find_spec(name) is not None for name in ('mmseg', 'mmcv', 'mmengine', 'openpyxl'))
if HAS_EVALUATION:
    from mmseg.registry import DATASETS
    from mmseg.utils import register_all_modules
    from open_clip.eva_clip.eva_vit_model import Attention
    from open_clip.eva_clip.model import CustomCLIP
    from evaluation import datasets  # noqa: F401
    from evaluation.segmentor import SAKISegmentation, get_cls_idx


class TinyCLIP(nn.Module):
    def __init__(self, patch_size=16):
        super().__init__()
        self.visual = nn.Module()
        self.visual.patch_embed = SimpleNamespace(patch_size=(patch_size, patch_size))
        block = nn.Module()
        block.attn = nn.Module()
        block.attn.scale = .5
        self.visual.blocks = nn.ModuleList([block])
        self.patch_size = patch_size
        self.register_buffer('basis', torch.eye(3))

    def encode_text(self, tokens):
        return self.basis[tokens[:, 0] % 3]

    def encode_dense(self, images, normalize=True, keep_shape=True, mode='qq'):
        features = F.avg_pool2d(images, self.patch_size)
        return F.normalize(features, dim=1) if normalize else features


def tokenize(texts):
    return torch.tensor([[sum(map(ord, text)) % 64] * 8 for text in texts])


def tiny_eva():
    return CustomCLIP(
        embed_dim=8,
        vision_cfg=dict(image_size=32, layers=2, width=16, head_width=8,
                        patch_size=16, mlp_ratio=2, eva_model_name='tiny',
                        subln=True, naiveswiglu=True, drop_path_rate=0.,
                        rope=True, intp_freq=True, pt_hw_seq_len=2),
        text_cfg=dict(context_length=8, vocab_size=64, width=16, heads=2, layers=1),
    )


def distributed_evaluation_worker(rank, rendezvous, vocabulary):
    torch.set_num_threads(1)
    dist.init_process_group('gloo', init_method=f'file://{rendezvous}', rank=rank, world_size=2)
    try:
        with mock.patch('evaluation.segmentor.create_model', return_value=tiny_eva()), \
             mock.patch('evaluation.segmentor.get_tokenizer', return_value=tokenize):
            model = SAKISegmentation('EVA02-CLIP-B-16', vocabulary, 'weights.pt',
                                     device='cpu', precision='fp32', slide_crop=32, slide_stride=16)
        wrapper = nn.parallel.DistributedDataParallel(model).eval()
        with torch.no_grad():
            samples = wrapper(torch.ones(1, 3, 17, 29) * (rank + 1), mode='predict')
        assert samples[0].pred_sem_seg.data.shape == (1, 17, 29)
        assert torch.isfinite(samples[0].seg_logits.data).all()
        assert all(parameter.grad is None for parameter in model.parameters())
    finally:
        dist.destroy_process_group()


class EvaluationCLITest(unittest.TestCase):
    def test_nested_overrides_preserve_types(self):
        values = config_overrides(['model.mode=qq', 'model.slide_crop=448',
                                   'test_dataloader.persistent_workers=False',
                                   'test_pipeline=[{"type": "PackSegInputs"}]'])
        self.assertEqual(values['model.slide_crop'], 448)
        self.assertIs(values['test_dataloader.persistent_workers'], False)
        self.assertEqual(values['test_pipeline'], [{'type': 'PackSegInputs'}])
        with self.assertRaises(ValueError):
            config_overrides(['missing_equals'])

    def test_all_benchmarks_forward_options_and_report_failures(self):
        with mock.patch('evaluation.eval_all.subprocess.run', side_effect=[SimpleNamespace(returncode=0), SimpleNamespace(returncode=1)]) as run:
            with self.assertRaisesRegex(SystemExit, 'voc21'):
                evaluate_all(['--datasets', 'voc20', 'voc21', '--checkpoint', 'weights.pt', '--mode', 'qq'])
        command = run.call_args_list[0].args[0]
        self.assertIn('evaluation.eval', command)
        self.assertIn('weights.pt', command)
        self.assertEqual(command[command.index('--mode') + 1], 'qq')


@unittest.skipUnless(HAS_EVALUATION, 'Install the evaluation extra to run MMSegmentation checks.')
class ZeroShotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        register_all_modules(init_default_scope=False)

    def build_segmentor(self, directory, patch_size=16, clip=None, **kwargs):
        vocabulary = Path(directory) / 'classes.txt'
        vocabulary.write_text('sky; wall\nairplane\n')
        with mock.patch('evaluation.segmentor.create_model', return_value=clip or TinyCLIP(patch_size)), \
             mock.patch('evaluation.segmentor.get_tokenizer', return_value=tokenize):
            model = SAKISegmentation('EVA02-CLIP-B-16', str(vocabulary), 'weights.pt',
                                     device='cpu', precision='fp32', slide_crop=32,
                                     slide_stride=16, **kwargs)
        return model.eval()

    def test_all_configurations_match_dataset_vocabularies(self):
        paths = list((ROOT / 'configs/zero_shot').glob('cfg_*.py'))
        self.assertEqual(len(paths), 8)
        for path in paths:
            config = prepare_config(parse_args(['--config', str(path), '--checkpoint', 'custom.pt', '--mode', 'qq', '--data-root', '/tmp/custom_data']))
            self.assertEqual(config.model.type, 'SAKISegmentation')
            self.assertEqual(config.model.checkpoint, 'custom.pt')
            self.assertEqual(config.model.mode, 'qq')
            self.assertEqual(config.test_dataloader.dataset.data_root, '/tmp/custom_data')
            words, indices = get_cls_idx(config.model.name_path)
            self.assertEqual(max(indices) + 1, len(DATASETS.get(config.dataset_type).METAINFO['classes']))
            self.assertGreaterEqual(len(words), max(indices) + 1)
            self.assertNotIn('visualization', config.default_hooks)

    def test_prompt_ensemble_synonyms_and_batch_threshold(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.build_segmentor(directory, prob_thd=.9, logit_scale=1.)
            self.assertEqual(model.query_features.shape, (3, 3))
            torch.testing.assert_close(model.query_features.norm(dim=1), torch.ones(3))
            logits = torch.tensor([[[[4.]], [[3.]], [[0.]]], [[[0.]], [[0.]], [[10.]]]])
            samples = model.postprocess_result(logits)
            self.assertEqual(samples[0].pred_sem_seg.data.item(), 0)
            self.assertEqual(samples[1].pred_sem_seg.data.item(), 1)
            self.assertEqual(samples[0].seg_logits.data.shape, (2, 1, 1))

    def test_sliding_windows_cover_edges_and_average_overlaps(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.build_segmentor(directory)
            image = torch.ones(1, 3, 45, 61)
            with mock.patch.object(model, 'forward_feature', side_effect=lambda crop: crop.new_full((1, 3, *crop.shape[-2:]), 2.)):
                logits = model.forward_slide(image, [{'ori_shape': (45, 61)}])
            torch.testing.assert_close(logits, torch.full((1, 3, 45, 61), 2.))
            for patch in (14, 16):
                model.patch_size = model.clip.patch_size = patch
                edge_logits = model.forward_feature(torch.ones(1, 3, 17, 29))
                self.assertEqual(edge_logits.shape, (1, 3, 17, 29))

    def test_scaled_attention_matches_segmentation_protocol(self):
        torch.manual_seed(3)
        attention = Attention(dim=8, num_heads=2, subln=True).eval()
        inputs = torch.randn(2, 5, 8)
        def expected(scale, mode):
            q = F.linear(inputs, attention.q_proj.weight, attention.q_bias)
            k = F.linear(inputs, attention.k_proj.weight)
            v = F.linear(inputs, attention.v_proj.weight, attention.v_bias)
            q, k, v = [part.reshape(2, 5, 2, 4).permute(0, 2, 1, 3).reshape(4, 5, 4) for part in (q, k, v)]
            weights = (q @ q.transpose(1, 2) * scale).softmax(-1)
            if mode == 'csa':
                weights = weights + (k @ k.transpose(1, 2) * scale).softmax(-1)
            output = (weights @ v).transpose(0, 1).contiguous().view(5, 2, 8).transpose(0, 1)
            return attention.proj_drop(attention.proj(attention.inner_attn_ln(output)))
        # Without an evaluator override, training retains its original scale.
        torch.testing.assert_close(attention.ss_attn(inputs, 'qq'), expected(1., 'qq'))
        attention.dense_attention_scale = attention.scale
        for mode in ('qq', 'csa'):
            torch.testing.assert_close(attention.ss_attn(inputs, mode), expected(attention.scale, mode))

    def test_real_eva_rotary_grid_handles_small_rectangular_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            model = self.build_segmentor(directory, clip=tiny_eva())
            results = model.predict(torch.randn(2, 3, 17, 29))
            self.assertEqual(len(results), 2)
            for result in results:
                self.assertEqual(result.pred_sem_seg.data.shape, (1, 17, 29))
                self.assertTrue(torch.isfinite(result.seg_logits.data).all())

    def test_distributed_evaluation_wrapper_runs_without_gradients(self):
        with tempfile.TemporaryDirectory() as directory:
            vocabulary = Path(directory) / 'classes.txt'
            vocabulary.write_text('sky\nairplane\n')
            mp.spawn(distributed_evaluation_worker,
                     args=(str(Path(directory) / 'rendezvous'), str(vocabulary)), nprocs=2)

    def test_mmseg_runner_evaluates_synthetic_voc_and_writes_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ('JPEGImages', 'SegmentationClass', 'ImageSets/Segmentation'):
                (root / name).mkdir(parents=True)
            Image.fromarray(np.full((16, 24, 3), 100, dtype=np.uint8)).save(root / 'JPEGImages/sample.jpg')
            labels = np.zeros((16, 24), dtype=np.uint8)
            labels[:, 12:] = 1
            Image.fromarray(labels).save(root / 'SegmentationClass/sample.png')
            (root / 'ImageSets/Segmentation/val.txt').write_text('sample\n')
            pipeline = [dict(type='LoadImageFromFile'), dict(type='Resize', scale=(32, 32), keep_ratio=True),
                        dict(type='LoadAnnotations'), dict(type='PackSegInputs')]
            output = root / 'results'
            arguments = ['--config', str(ROOT / 'configs/zero_shot/cfg_voc21.py'),
                         '--checkpoint', str(root / 'exported.pt'), '--data-root', str(root),
                         '--device', 'cpu', '--precision', 'fp32', '--mode', 'qq', '--work-dir', str(output),
                         '--cfg-options', 'test_dataloader.num_workers=0', 'test_dataloader.persistent_workers=False',
                         f'test_dataloader.dataset.pipeline={pipeline!r}', 'model.slide_crop=32', 'model.slide_stride=16']
            with mock.patch('evaluation.segmentor.create_model', return_value=TinyCLIP()), \
                 mock.patch('evaluation.segmentor.get_tokenizer', return_value=tokenize):
                results = main(arguments)
            self.assertEqual(results['Model'], 'SAKI')
            self.assertTrue(all(np.isfinite(results[key]) for key in ('mIoU', 'mAcc', 'aAcc')))
            self.assertEqual(json.loads((output / 'results.json').read_text())['Model'], 'SAKI')
            self.assertTrue((output / 'results.xlsx').is_file())
            self.assertIn('mIoU', (output / 'results.txt').read_text())


if __name__ == '__main__':
    unittest.main()
