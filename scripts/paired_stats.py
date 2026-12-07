"""Paired statistics for two segmentation runs scored on the SAME test cases.
CPU only. Usage:
  python paired_stats.py A.csv B.csv --metric tumor_dice --id case [--margin 0.02] [--pos-col n_lesions_gt]
Inputs: per_case.csv from each run (one row per case). No numbers are invented:
the script only reads what the CSVs contain and prints what it computed.
Outputs: mean/median diff, paired bootstrap 95% CI (10k resamples, seed 0),
Wilcoxon signed-rank p, equivalence test (TOST via bootstrap CI inside +-margin),
and (if --pos-col given) the same on positive-only cases.
"""
import argparse, numpy as np, pandas as pd
from scipy.stats import wilcoxon
ap = argparse.ArgumentParser()
ap.add_argument('a'); ap.add_argument('b')
ap.add_argument('--metric', required=True); ap.add_argument('--id', default='case')
ap.add_argument('--margin', type=float, default=0.02)
ap.add_argument('--pos-col', default=None)
ap.add_argument('--n-boot', type=int, default=10000)
x = ap.parse_args()
A = pd.read_csv(x.a).set_index(x.id); B = pd.read_csv(x.b).set_index(x.id)
ids = A.index.intersection(B.index)
assert len(ids) > 0, 'no shared case ids'
print(f'shared cases: {len(ids)} (A {len(A)}, B {len(B)})')
def report(mask, name):
    d = (A.loc[ids, x.metric] - B.loc[ids, x.metric])[mask].dropna().values
    n = len(d); rng = np.random.default_rng(0)
    bs = rng.choice(d, (x.n_boot, n)).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    try: p = wilcoxon(d).pvalue
    except ValueError: p = float('nan')
    eq = (lo > -x.margin) and (hi < x.margin)
    print(f'[{name}] n={n} mean(A-B)={d.mean():+.4f} median={np.median(d):+.4f} '
          f'95%CI[{lo:+.4f},{hi:+.4f}] wilcoxon p={p:.3f} '
          f'equivalent within +-{x.margin}: {eq}')
report(np.ones(len(ids), bool), 'all cases')
if x.pos_col:
    m = (A.loc[ids, x.pos_col] > 0).values
    report(m, 'positive-only')
