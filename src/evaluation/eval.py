"""Evaluate a SAKI checkpoint on a zero-shot semantic segmentation benchmark."""

import argparse
import ast
import json
import os
from pathlib import Path


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', '-c', default='configs/zero_shot/cfg_voc21.py')
    parser.add_argument('--checkpoint', help='Override model.checkpoint with exported SAKI weights.')
    parser.add_argument('--data-root', help='Override this benchmark dataset root.')
    parser.add_argument('--backbone', help='Override model.clip_type, for example EVA02-CLIP-L-14-336.')
    parser.add_argument('--mode', choices=['qq', 'csa', 'kk', 'vv', 'all', 'vanilla', 'maskclip'])
    parser.add_argument('--precision', choices=['amp', 'amp_bf16', 'bf16', 'fp32'])
    parser.add_argument('--device', help='Explicit model device, for example cpu or cuda:0.')
    parser.add_argument('--work-dir', help='Defaults to logs/zero_shot/<config name>.')
    parser.add_argument('--results-file', help='Excel summary; defaults to <work-dir>/results.xlsx.')
    parser.add_argument('--launcher', choices=['none', 'pytorch', 'slurm', 'mpi'], default='none')
    parser.add_argument('--local-rank', '--local_rank', type=int, default=0)
    parser.add_argument('--cfg-options', nargs='+', default=[], metavar='KEY=VALUE',
                        help='Override nested config fields, e.g. model.slide_crop=448.')
    return parser.parse_args(argv)


def config_overrides(options):
    overrides = {}
    for option in options:
        key, separator, value = option.partition('=')
        if not key or not separator:
            raise ValueError(f'Expected KEY=VALUE, got {option!r}')
        try:
            overrides[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            overrides[key] = value
    return overrides


def prepare_config(args):
    from mmengine.config import Config

    config_path = Path(args.config).expanduser().resolve()
    config = Config.fromfile(str(config_path))
    config.merge_from_dict(config_overrides(args.cfg_options))
    for option, field in [('checkpoint', 'checkpoint'), ('backbone', 'clip_type'),
                          ('mode', 'mode'), ('precision', 'precision'), ('device', 'device')]:
        value = getattr(args, option)
        if value is not None:
            config.model[field] = value
    if args.data_root is not None:
        config.data_root = args.data_root
        config.test_dataloader.dataset.data_root = args.data_root
    name_path = Path(config.model.name_path).expanduser()
    if not name_path.is_absolute():
        name_path = config_path.parent / name_path
    config.model.name_path = str(name_path.resolve())
    config.launcher = args.launcher
    config.work_dir = str(Path(args.work_dir or Path('logs/zero_shot') / config_path.stem.removeprefix('cfg_')))
    return config


def append_result(path, results):
    import openpyxl

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = ('Model', 'Backbone', 'Dataset', 'Checkpoint', 'aAcc', 'mIoU', 'mAcc')
    if path.exists():
        workbook = openpyxl.load_workbook(path)
    else:
        workbook = openpyxl.Workbook()
        workbook.active.append(columns)
    workbook.active.append([results.get(column) for column in columns])
    workbook.save(path)
    workbook.close()


def main(argv=None):
    args = parse_args(argv)
    os.environ.setdefault('LOCAL_RANK', str(args.local_rank))
    try:
        from mmengine.runner import Runner
        # Registration is explicit so the training package does not require MMSeg.
        from evaluation import datasets, segmentor  # noqa: F401
    except ImportError as error:
        raise RuntimeError("Install a compatible MMCV build and the SAKI evaluation extra: pip install -e '.[evaluation]'") from error
    config = prepare_config(args)
    runner = Runner.from_cfg(config)
    results = runner.test()
    results.update(Model='SAKI', Backbone=config.model.clip_type,
                   Dataset=config.dataset_type, Checkpoint=str(config.model.checkpoint))
    if runner.rank == 0:
        output = Path(config.work_dir)
        output.mkdir(parents=True, exist_ok=True)
        with (output / 'results.json').open('w', encoding='utf-8') as handle:
            json.dump(results, handle, indent=2)
            handle.write('\n')
        with (output / 'results.txt').open('a', encoding='utf-8') as handle:
            handle.write(f'{Path(args.config).name}\n')
            handle.writelines(f'{key}: {value}\n' for key, value in results.items())
        append_result(args.results_file or output / 'results.xlsx', results)
    return results


if __name__ == '__main__':
    main()
