"""Run all eight SAKI zero-shot segmentation configurations sequentially."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

BENCHMARKS = ('ade20k', 'city_scapes', 'coco_object', 'coco_stuff164k',
              'context59', 'context60', 'voc20', 'voc21')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config-dir', type=Path, default=Path('configs/zero_shot'))
    parser.add_argument('--datasets', nargs='+', choices=BENCHMARKS, default=BENCHMARKS)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('logs/zero_shot'))
    parser.add_argument('--mode', choices=['qq', 'csa', 'kk', 'vv', 'all', 'vanilla', 'maskclip'])
    parser.add_argument('--backbone')
    parser.add_argument('--precision', choices=['amp', 'amp_bf16', 'bf16', 'fp32'])
    args, extra = parser.parse_known_args(argv)
    environment = os.environ.copy()
    source_root = str(Path(__file__).resolve().parents[1])
    environment['PYTHONPATH'] = source_root + (os.pathsep + environment['PYTHONPATH'] if environment.get('PYTHONPATH') else '')
    failed = []
    for dataset in args.datasets:
        command = [sys.executable, '-m', 'evaluation.eval',
                   '--config', str(args.config_dir / f'cfg_{dataset}.py'),
                   '--checkpoint', args.checkpoint, '--work-dir', str(args.work_dir / dataset)]
        for option in ('mode', 'backbone', 'precision'):
            value = getattr(args, option)
            if value is not None:
                command.extend([f'--{option}', value])
        result = subprocess.run(command + extra, env=environment, check=False)
        if result.returncode:
            failed.append(dataset)
    if failed:
        raise SystemExit(f"Evaluation failed for: {', '.join(failed)}")


if __name__ == '__main__':
    main()
