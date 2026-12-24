#!/usr/bin/env python3
"""Stage archived inputs for historical training commands. No training is run."""
import argparse
import hashlib
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parent
A = ROOT / 'artifacts'
C = ROOT / 'code'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, help='Extracted Kaggle dataset containing train/, test/, train.csv, sample_submission.csv')
    parser.add_argument('--check', action='store_true', help='Validate inputs without creating any files')
    args = parser.parse_args()
    pairs = []
    for name, src in [('train_manifest.csv', A/'train_manifest.csv'), ('cv_folds.csv', A/'cv_folds.csv'), ('validation_split.csv', A/'E04_D00/validation_split.csv')]:
        pairs.extend([(src, ROOT/'data'/name), (src, C/'data'/name)])
    pairs.append((A/'E04_D00/image_statistics.csv', ROOT/'data/processed/eda_results/image_statistics.csv'))
    pairs.append((ROOT/'data/alien_annotations.csv', C/'data/alien_annotations.csv'))
    pairs.append((A/'E02/dinov2/pseudo/pseudo_teacher_v2_global090.csv', C/'results/teacher_v2/pseudo_teacher_v2_global090.csv'))
    for i in range(5):
        pairs.extend([
            (A/f'E05/pseudo/teacher_round1_pseudo_fold_{i}.csv', C/f'results/teacher_siglip_dinov3/pseudo_fold_{i}.csv'),
            (A/f'E05/pseudo/noanom_pseudo_fold_{i}.csv', C/f'results/shift_pilot/pseudo_noanom/pseudo_fold_{i}.csv'),
            (A/f'E06/pseudo_round2/pseudo_fold_{i}.csv', C/f'results/pseudo_round2/pseudo_fold_{i}.csv'),
        ])
    pairs.extend([(A/'E05/pseudo/teacher_round1_summary.json', C/'results/teacher_siglip_dinov3/teacher_summary.json'), (A/'E06/pseudo_round2/teacher_summary.json', C/'results/pseudo_round2/teacher_summary.json')])
    # Validate all inputs and existing destinations before any writes.
    for src, dst in pairs:
        if not src.is_file():
            raise SystemExit(f'Missing archived input: {src.relative_to(ROOT)}')
        if dst.is_symlink() or (dst.exists() and (not dst.is_file() or digest(dst) != digest(src))):
            raise SystemExit(f'Existing destination differs; not overwritten: {dst.relative_to(ROOT)}')
    raw = args.raw_dir.expanduser().resolve() if args.raw_dir else None
    if raw is not None:
        if not all((raw/n).is_dir() for n in ('train','test')) or not all((raw/n).is_file() for n in ('train.csv','sample_submission.csv')):
            raise SystemExit('Invalid --raw-dir: expected train/, test/, train.csv and sample_submission.csv')
        for dst in (ROOT/'data/raw', C/'data/raw'):
            if (dst.exists() or dst.is_symlink()) and dst.resolve() != raw:
                raise SystemExit(f'Existing raw path differs: {dst}')
    if not args.check:
        for src, dst in pairs:
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
        if raw is not None:
            for dst in (ROOT/'data/raw', C/'data/raw'):
                if not dst.exists():
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    dst.symlink_to(raw, target_is_directory=True)
    print(f'OK: {len(pairs)} input mappings ' + ('validated' if args.check else 'staged'))
    print('Archived inputs unchanged. No model training performed.')
    if raw is None:
        print('Raw dataset not configured; use --raw-dir before training or replaying 00a.')
    print('R2 fold-0 historical SHA-256 discrepancy remains documented in E06.')
    print('Historical checkpoint-dependent diagnostics still require trained checkpoints.')


if __name__ == '__main__':
    main()
