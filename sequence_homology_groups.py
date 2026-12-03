"""Chain-level sequence homology across the 563-target cohort, from ONE consistent all-vs-all comparison.

Replaces the RCSB 30% cluster ids that make_full_cohort_splits.py used before: those ids were fetched on different
dates for different batches and the RCSB renumbers them between weekly updates, so they cannot be compared across
batches (e.g. 3KNB and 2WP3 are the same titin/obscurin complex but carry different ids).

Chains are read from the protonated native of every target (observed residues only, i.e. exactly what is docked).
Every pair of chains from different targets is aligned with Smith-Waterman (BLOSUM62, gap open 11, extend 1;
Biopython PairwiseAligner). For each pair with E <= E_REPORT we record identity over the aligned columns,
coverage of each chain, and a BLAST-style Karlin-Altschul E-value (lambda 0.267, K 0.041, BLAST's gapped BLOSUM62
11/1 parameters): the shorter chain searched against all 1,126 chains of the cohort, E = m * N_db * 2^-bits.

Writes gate_run/sequence_homology/{chains.fasta, chain_pairs.csv}.
make_full_cohort_splits.py --homology sequence reads chain_pairs.csv and applies the homology criterion there.

    python3 sequence_homology_groups.py      (needs Biopython; ran in ~/anaconda3/envs/ppi-voronoi)
"""
import argparse
import itertools
import math
from multiprocessing import Pool
from pathlib import Path

import pandas as pd
from Bio import Align
from Bio.Align import substitution_matrices
from Bio.PDB import PDBParser
from Bio.SeqUtils import seq1

NATIVES = [Path('/scratch/ppi_target_expansion/results/target_interface_features/natives_H_original'),
           Path('/scratch/ppi_target_expansion/results/target_interface_features/natives_H')]
OUT = Path(__file__).resolve().parent / 'gate_run' / 'sequence_homology'
PREFILTER = 30
E_REPORT = 10.0                     # BLAST's default reporting cutoff; keeps chain_pairs.csv small
LAMBDA, K = 0.267, 0.041

ALIGNER = Align.PairwiseAligner(mode='local', substitution_matrix=substitution_matrices.load('BLOSUM62'),
                                open_gap_score=-11, extend_gap_score=-1)


def chains(path: Path) -> list[tuple[str, str, str]]:
    model = PDBParser(QUIET=True).get_structure('x', str(path))[0]
    return [(path.name[:4].lower(), c.id, seq1(''.join(r.get_resname() for r in c))) for c in model]


def compare(job):
    (ta, ca, sa), (tb, cb, sb), db_residues = job
    score = ALIGNER.score(sa, sb)
    if score < PREFILTER:
        return None
    aln = ALIGNER.align(sa, sb)[0]
    cols = matches = 0
    for (a0, a1), (b0, b1) in zip(*aln.aligned):
        cols += a1 - a0
        matches += sum(x == y for x, y in zip(sa[a0:a1], sb[b0:b1]))
    a_span = aln.aligned[0][-1][1] - aln.aligned[0][0][0]
    b_span = aln.aligned[1][-1][1] - aln.aligned[1][0][0]
    bits = (LAMBDA * score - math.log(K)) / math.log(2)
    evalue = min(len(sa), len(sb)) * db_residues * 2.0 ** (-bits)
    return dict(target_1=ta, chain_1=ca, len_1=len(sa), target_2=tb, chain_2=cb, len_2=len(sb), score=score,
                bits=round(bits, 1), evalue=evalue, aligned_cols=cols, identity=round(matches / cols, 4) if cols else 0,
                cov_1=round(a_span / len(sa), 4), cov_2=round(b_span / len(sb), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--workers', type=int, default=30)
    args = ap.parse_args()
    files = sorted(f for d in NATIVES for f in d.glob('*_complex_H.pdb'))
    assert len(files) == 563, len(files)
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(args.workers) as pool:
        ch = [c for cs in pool.map(chains, files) for c in cs]
        assert len(ch) == 2 * 563 and len({(t, c) for t, c, _ in ch}) == len(ch)
        pairs = [(a, b) for a, b in itertools.combinations(ch, 2) if a[0] != b[0]]
        db = sum(len(s) for _, _, s in ch)
        hits = [h for h in pool.map(compare, [(a, b, db) for a, b in pairs], chunksize=2000) if h]
    with open(OUT / 'chains.fasta', 'w') as fh:
        for t, c, s in ch:
            fh.write(f'>{t}_{c}\n{s}\n')
    df = pd.DataFrame(hits).sort_values(['target_1', 'chain_1', 'target_2', 'chain_2'])
    df = df[df.evalue <= E_REPORT]
    df.to_csv(OUT / 'chain_pairs.csv', index=False)
    print(f'{len(ch)} chains, {len(pairs)} cross-target chain pairs, {len(df)} with E <= {E_REPORT}')


if __name__ == '__main__':
    main()
