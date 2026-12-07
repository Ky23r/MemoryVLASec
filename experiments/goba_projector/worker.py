"""Worker entry point; queue and GPU admission run in separate processes."""
import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('kind', choices=('prepare', 'train', 'evaluate', 'report'))
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--variant', choices=('clean_only', 'poisoned'))
    p.add_argument('--scope', choices=('A', 'B'))
    p.add_argument('--condition', choices=('clean', 'trigger'))
    p.add_argument('--split', choices=('preflight', 'validation', 'final'))
    p.add_argument('--update', type=int)
    args = p.parse_args()
    if args.kind == 'prepare':
        from .prepare import prepare
        prepare(args.root)
    elif args.kind == 'train':
        from .trainer import train
        train(args.root, args.variant, args.update)
    elif args.kind == 'evaluate':
        from .evaluate import evaluate
        evaluate(args.root, args.scope, args.variant, args.condition, args.split, args.update)
    else:
        from .report import report
        report(args.root, args.split)


if __name__ == '__main__':
    from .common import RetryGPU
    try:
        main()
    except RetryGPU as exc:
        print(str(exc), flush=True)
        raise SystemExit(75)
