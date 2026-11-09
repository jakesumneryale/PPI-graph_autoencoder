"""Split manifests for the cohort-size comparison (350-target batch-1 cohort vs the full 563-target cohort).

Both arms use one stratified fold of gate_run/full_cohort_splits (strict homolog policy: val/test hold only targets
with no 30% chain-cluster homolog anywhere in the 563) with identical val and test targets; they differ only in train:

* batch1_cohort: the original-146 and batch-1 targets of the fold's train split (the cohort used so far)
* full_cohort:   the fold's full train split (+ batch 2 and batch 3)

The committed manifests list targets only; cluster/submit_cohort_size_comparison.sh writes staged copies with paths
into one symlink data directory per arm (train_gate.py requires the directory to hold exactly the manifest's targets).
"""
import argparse
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--fold', type=int, default=2)
    parser.add_argument('--splits', type=Path, default=ROOT / 'gate_run' / 'full_cohort_splits')
    parser.add_argument('--out', type=Path, default=ROOT / 'gate_run' / 'cohort_size_comparison')
    args = parser.parse_args()

    base = json.loads((args.splits / f'stratified_fold{args.fold}.json').read_text())
    source = pd.read_csv(args.splits / 'target_assignments.csv', index_col=0).source
    splits = {s: sorted(v['targets']) for s, v in base['splits'].items()}
    arms = {
        'batch1_cohort': {**splits, 'train': [t for t in splits['train'] if source[t] in ('original_146', 'batch1')]},
        'full_cohort': splits,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    for arm, arm_splits in arms.items():
        payload = {
            'arm': arm,
            'base_manifest': f'full_cohort_splits/stratified_fold{args.fold}.json',
            'splits': {s: {'target_count': len(ts), 'by_source': source[ts].value_counts().sort_index().to_dict(), 'targets': ts}
                       for s, ts in arm_splits.items()},
        }
        (args.out / f'target_splits_{arm}.json').write_text(json.dumps(payload, indent=2) + '\n', encoding='ascii')
        (args.out / f'targets_{arm}.txt').write_text(''.join(f'{t}\n' for t in sorted(set().union(*arm_splits.values()))))
        print(arm, {s: f"{len(ts)} {source[ts].value_counts().sort_index().to_dict()}" for s, ts in arm_splits.items()})


if __name__ == '__main__':
    main()
