
import json
import logging
import os
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch import optim
from torch.cuda.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel

from open_clip import create_model, create_model_and_transforms, get_tokenizer
from training.data import get_data
from training.distributed import broadcast_object, init_distributed_device, is_master
from training.file_utils import pt_load
from training.logger import setup_logging
from training.params import parse_args
from training.saki import SAKITrainingModel
from training.scheduler import const_lr, const_lr_cooldown, cosine_lr
from training.train import evaluate, student_teacher_ensemble, train_one_epoch
from training.utils import build_vfm, freeze_parameters


def random_seed(seed=42, rank=0):
    torch.manual_seed(seed + rank)
    np.random.seed(seed + rank)
    random.seed(seed + rank)


def load_training_checkpoint(path, student, optimizer=None, scaler=None, evaluation=False):
    checkpoint = pt_load(str(path), map_location="cpu")
    if evaluation:
        state = checkpoint.get("state_dict", checkpoint)
    else:
        state = checkpoint.get("student_state_dict", checkpoint.get("state_dict", checkpoint))
    if all(key.startswith("module.") for key in state):
        state = {key[7:]: value for key, value in state.items()}
    student.load_state_dict(state)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scaler is not None and "scaler" in checkpoint:
        scaler.load_state_dict(checkpoint["scaler"])
    return checkpoint.get("epoch", 0)


def main(argv=None):
    args = parse_args(argv)
    if not args.train_data and not args.val_data:
        raise ValueError("Specify --train-data or --val-data, or a training --config.")
    device = init_distributed_device(args)
    if device.type == "cpu" and args.precision != "fp32":
        raise ValueError("Use --precision fp32 for CPU execution.")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if args.name is None:
        name = "SAKI-" + datetime.now().strftime("%Y_%m_%d-%H_%M_%S")
        args.name = broadcast_object(args, name) if args.distributed else name
    log_directory = Path(args.logs) / args.name
    log_directory.mkdir(parents=True, exist_ok=True)
    log_path = log_directory / (f"out-{args.rank}.log" if args.log_local else "out.log")
    setup_logging(str(log_path) if is_master(args, local=args.log_local) else None,
                  logging.DEBUG if args.debug else logging.INFO)
    args.checkpoint_path = str(log_directory / "checkpoints")
    args.save_logs = is_master(args)
    Path(args.checkpoint_path).mkdir(parents=True, exist_ok=True)
    if is_master(args):
        configuration = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        (log_directory / "params.json").write_text(json.dumps(configuration, indent=2) + "\n")
    logging.info("SAKI backbone: %s; visual teacher: %s; device: %s", args.model, args.use_vfm, device)

    random_seed(args.seed)
    student, preprocess_train, preprocess_val = create_model_and_transforms(
        args.model, args.pretrained, device=device, precision=args.precision,
        cache_dir=args.cache_dir, det_image_size=args.det_image_size,
        dataset_type=args.dataset_type, output_dict=True, args=args,
    )
    args.input_size = args.image_crop_size if args.image_crop_size > 0 else student.visual.image_size
    random_seed(args.seed, args.rank)
    optimizer, scaler, teacher, vfm = None, None, None, None
    if args.train_data:
        teacher = create_model(args.model, args.pretrained, device=device,
                               precision=args.precision, cache_dir=args.cache_dir)
        teacher.requires_grad_(False).eval()
        if args.lock_image:
            student.lock_image_tower(unlocked_groups=args.lock_image_unlocked_groups,
                                     freeze_bn_stats=args.lock_image_freeze_bn_stats)
        if args.grad_checkpointing:
            student.set_grad_checkpointing()
        student = freeze_parameters(student, args)
        if args.use_bn_sync:
            student = torch.nn.SyncBatchNorm.convert_sync_batchnorm(student)
        vfm = build_vfm(args.use_vfm, args.vfm_checkpoint, args.vfm_repo).to(device)
        if args.precision == "bf16":
            vfm = vfm.bfloat16()
        decay, no_decay = [], []
        for name, parameter in student.named_parameters():
            if parameter.requires_grad:
                excluded = parameter.ndim < 2 or any(key in name for key in ("bn", "ln", "bias", "logit_scale"))
                (no_decay if excluded else decay).append(parameter)
        optimizer = optim.AdamW([
            {"params": no_decay, "weight_decay": 0.},
            {"params": decay, "weight_decay": args.wd},
        ], lr=args.lr, betas=(args.beta1, args.beta2), eps=args.eps)
        scaler = GradScaler() if args.precision == "amp" else None

    start_epoch = 0
    if args.resume:
        start_epoch = load_training_checkpoint(args.resume, student, optimizer, scaler,
                                              evaluation=not bool(args.train_data))
        logging.info("Loaded checkpoint %s (epoch %d)", args.resume, start_epoch)
    data = get_data(args, (preprocess_train, preprocess_val), epoch=start_epoch,
                    tokenizer=get_tokenizer(args.model))
    if "train" not in data:
        return evaluate(student, data, start_epoch, args)
    batches = data["train"].dataloader.num_batches
    if not batches:
        raise ValueError("Training loader is empty; reduce batch size or provide more images.")
    steps = batches * args.epochs
    if args.lr_scheduler == "cosine":
        scheduler = cosine_lr(optimizer, args.lr, args.warmup, steps)
    elif args.lr_scheduler == "const":
        scheduler = const_lr(optimizer, args.lr, args.warmup, steps)
    else:
        scheduler = const_lr_cooldown(optimizer, args.lr, args.warmup, steps,
                                      batches * args.epochs_cooldown,
                                      args.lr_cooldown_power, args.lr_cooldown_end)
    training_model = SAKITrainingModel(student)
    if args.distributed:
        training_model = DistributedDataParallel(
            training_model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=not args.ddp_static_graph,
            static_graph=args.ddp_static_graph,
        )
    writer = None
    if args.use_tensorboard and is_master(args):
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(log_dir=str(log_directory))
    try:
        if not args.skip_first_eval:
            evaluate(student, data, start_epoch, args)
        for epoch in range(start_epoch, args.epochs):
            train_one_epoch(training_model, teacher, vfm, data, epoch, optimizer,
                            scaler, scheduler, writer, args)
            completed_epoch = epoch + 1
            student_state = student.state_dict()
            target_state = student_teacher_ensemble(student_state, teacher.state_dict(), args.alpha)
            if is_master(args):
                checkpoint = {
                    "epoch": completed_epoch, "name": args.name,
                    "state_dict": target_state, "student_state_dict": student_state,
                    "optimizer": optimizer.state_dict(),
                }
                if scaler is not None:
                    checkpoint["scaler"] = scaler.state_dict()
                saved = completed_epoch == args.epochs or (args.save_frequency > 0 and completed_epoch % args.save_frequency == 0)
                if saved:
                    torch.save(checkpoint, Path(args.checkpoint_path) / f"epoch_{completed_epoch}.pt")
                if saved and args.delete_previous_checkpoint:
                    previous = Path(args.checkpoint_path) / f"epoch_{completed_epoch - 1}.pt"
                    previous.unlink(missing_ok=True)
                if args.save_most_recent:
                    temporary = Path(args.checkpoint_path) / "tmp.pt"
                    torch.save(checkpoint, temporary)
                    os.replace(temporary, Path(args.checkpoint_path) / "epoch_latest.pt")
            if args.zeroshot_frequency > 0 and (completed_epoch % args.zeroshot_frequency == 0 or completed_epoch == args.epochs):
                # Reuse the student for validation without allocating a third CLIP model.
                student_state = {key: value.detach().clone() for key, value in student_state.items()}
                student.load_state_dict(target_state)
                try:
                    metrics = evaluate(student, data, completed_epoch, args)
                    if writer is not None:
                        for name, value in metrics.items():
                            writer.add_scalar(f"val/{name}", value, completed_epoch)
                finally:
                    student.load_state_dict(student_state)
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    main(sys.argv[1:])
