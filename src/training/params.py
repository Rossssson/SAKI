"""SAKI command-line options and portable JSON training configurations."""

import argparse
import json
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train or evaluate SAKI.")
    parser.add_argument("--config", type=Path, help="JSON configuration; CLI options override its values.")
    parser.add_argument("--model", default="EVA02-CLIP-B-16", choices=["EVA02-CLIP-B-16", "EVA02-CLIP-L-14-336"], help="Vision-language backbone for SAKI.")
    parser.add_argument("--pretrained", default="eva")
    parser.add_argument("--cache-dir", default="checkpoints/EVA02_CLIP_B_psz16_s8B.pt", help="Local EVA-CLIP checkpoint file.")
    parser.add_argument("--use-vfm", "--use_vfm", dest="use_vfm", default="dinov2-B", choices=["dinov2-B", "dinov2-L", "dino-B-8", "dino-B-16", "sam-B", "sam-L"])
    parser.add_argument("--vfm-repo", default="", help="Optional local torch.hub repository for offline use.")
    parser.add_argument("--vfm-checkpoint", default="", help="Optional local teacher weights; required for SAM unless in checkpoints/.")
    parser.add_argument("--mode", default="qq_vfm_distill", choices=["qq_vfm_distill", "csa_vfm_distill"])
    parser.add_argument("--loss-content-weight", "--loss_content_weight", dest="loss_content_weight", type=float, default=1.0)
    parser.add_argument("--loss-context-weight", "--loss_context_weight", dest="loss_context_weight", type=float, default=0.1)
    parser.add_argument("--dataset-type", choices=["grid_distill", "proposals_distill"], default="grid_distill")
    parser.add_argument("--test-type", choices=["coco_panoptic"], default="coco_panoptic")
    parser.add_argument("--train-data", default="")
    parser.add_argument("--train-image-root", default="data/coco/train2017")
    parser.add_argument("--train-ceph-root", default="")
    parser.add_argument("--val-data", default="")
    parser.add_argument("--val-image-root", default="data/coco/val2017")
    parser.add_argument("--val-segm-root", default="data/coco/annotations/panoptic_val2017")
    parser.add_argument("--embed-path", default="metadata/coco_panoptic_clip_hand_craft_EVACLIP_ViTB16.npy")
    parser.add_argument("--det-image-size", type=int, default=560)
    parser.add_argument("--downsample-factor", type=int, default=16)
    parser.add_argument("--image-crop-size", type=int, default=-1)
    parser.add_argument("--max-boxes", type=int, default=20)
    parser.add_argument("--max-split", type=int, default=6)
    parser.add_argument("--min-size", type=int, default=8)
    parser.add_argument("--max-size", type=int, default=1024)
    parser.add_argument("--crop-scale", type=float, default=1.0)
    parser.add_argument("--train-ratio", type=float, default=1.0)
    parser.add_argument("--pre-transforms", action="store_true")
    parser.add_argument("--image-ave-pool", action="store_true")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--wd", type=float, default=0.1)
    parser.add_argument("--beta1", type=float, default=0.9)
    parser.add_argument("--beta2", type=float, default=0.999)
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--lr-scheduler", choices=["cosine", "const", "const-cooldown"], default="cosine")
    parser.add_argument("--epochs-cooldown", type=int)
    parser.add_argument("--lr-cooldown-end", type=float, default=0.0)
    parser.add_argument("--lr-cooldown-power", type=float, default=1.0)
    parser.add_argument("--skip-scheduler", action="store_true")
    parser.add_argument("--grad-clip-norm", type=float)
    parser.add_argument("--accum-freq", type=int, choices=[1], default=1)
    parser.add_argument("--precision", choices=["amp", "amp_bf16", "amp_bfloat16", "bf16", "fp32"], default="amp")
    parser.add_argument("--alpha", type=float, default=0.7, help="Student weight when exporting the student/teacher ensemble; 1 disables ensembling.")
    parser.add_argument("--lock-image", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lock-image-unlocked-groups", type=int, default=12)
    parser.add_argument("--lock-image-freeze-bn-stats", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--grad-checkpointing", action="store_true")
    parser.add_argument("--use-bn-sync", action="store_true")
    parser.add_argument("--ddp-static-graph", action="store_true")
    parser.add_argument("--dist-url", default="env://")
    parser.add_argument("--dist-backend", default="nccl")
    parser.add_argument("--no-set-device-rank", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--logs", default="logs")
    parser.add_argument("--name", default=None)
    parser.add_argument("--use-tensorboard", action="store_true")
    parser.add_argument("--log-local", action="store_true")
    parser.add_argument("--debug", action="store_true")
    parser.add_argument("--log-every-n-steps", type=int, default=100)
    parser.add_argument("--save-frequency", type=int, default=1)
    parser.add_argument("--save-most-recent", action="store_true")
    parser.add_argument("--delete-previous-checkpoint", action="store_true")
    parser.add_argument("--zeroshot-frequency", type=int, default=1)
    parser.add_argument("--skip-first-eval", action="store_true")
    parser.add_argument("--resume", help="Training checkpoint or model weights.")
    parser.add_argument("--eval", action="store_true")
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        with preliminary.config.open(encoding="utf-8") as handle:
            configuration = json.load(handle)
        if not isinstance(configuration, dict):
            parser.error("Configuration must be a JSON object.")
        known = {action.dest for action in parser._actions} - {"help", "config"}
        unknown = set(configuration) - known
        if unknown:
            parser.error(f"Unknown configuration fields: {', '.join(sorted(unknown))}")
        for action in parser._actions:
            if action.dest not in configuration:
                continue
            value = configuration[action.dest]
            if action.choices is not None and value not in action.choices:
                parser.error(f"Invalid {action.dest}: {value}")
            if isinstance(action, (argparse._StoreTrueAction, argparse.BooleanOptionalAction)) and not isinstance(value, bool):
                parser.error(f"{action.dest} must be a boolean.")
            if action.type and value is not None:
                if action.type in (int, float) and (isinstance(value, bool) or not isinstance(value, (int, float))):
                    parser.error(f"{action.dest} must be numeric.")
                if action.type is int and not isinstance(value, int):
                    parser.error(f"{action.dest} must be an integer.")
        parser.set_defaults(**configuration)
    args = parser.parse_args(argv)
    for field in ("batch_size", "epochs", "det_image_size", "downsample_factor", "max_boxes", "max_split", "log_every_n_steps"):
        if getattr(args, field) <= 0:
            parser.error(f"{field} must be positive.")
    if args.accum_freq != 1:
        parser.error("SAKI requires accum_freq=1.")
    if args.workers < 0 or args.zeroshot_frequency < 0:
        parser.error("workers and zeroshot_frequency must be nonnegative.")
    if not 0 < args.train_ratio <= 1 or not 0 <= args.alpha <= 1:
        parser.error("train_ratio must be in (0, 1] and alpha in [0, 1].")
    if args.lr_scheduler == "const-cooldown" and args.epochs_cooldown is None:
        parser.error("const-cooldown requires --epochs-cooldown.")
    if args.eval:
        args.train_data = ""
    return args
