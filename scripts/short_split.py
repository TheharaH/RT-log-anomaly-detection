# short_split.py  (extra option O1): recall on short vs longer abnormal sessions, per run.
# Usage: python scripts/short_split.py data/hdfs_deeplog results/RUN1 results/RUN2 ...
# "short" = a session with at most 10 keys (it gets one single padded window); "long" = more than 10 keys.
import json
import os
import sys

import numpy as np
import pandas as pd

data_dir, runs = sys.argv[1], sys.argv[2:]
H = 10
len_ab = np.array([len(l.split()) for l in open(os.path.join(data_dir, "hdfs_test_abnormal")) if l.strip()])
assert len(len_ab) == 16838
rows = []
for r in runs:
    pred = pd.read_csv(os.path.join(r, "predictions_g9.csv"))
    ab = pred[pred.label == 1].copy()
    ab["n_keys"] = ab.session_id.str.split("_").str[1].astype(int).map(lambda i: len_ab[i])
    short = ab[ab.n_keys <= H]
    long_ = ab[ab.n_keys > H]
    tp, fp = int(((pred.label == 1) & (pred.pred == 1)).sum()), int(((pred.label == 0) & (pred.pred == 1)).sum())
    fn = int(((pred.label == 1) & (pred.pred == 0)).sum())
    p, rc = tp / (tp + fp), tp / (tp + fn)
    miss_short = int((short.pred == 0).sum())
    rows.append({"run": os.path.basename(r.rstrip("/")), "P": round(p, 4), "R": round(rc, 4),
                 "F1": round(2 * p * rc / (p + rc), 4), "FP": fp, "FN": fn,
                 "short n": len(short), "short recall": round(float(short.pred.mean()), 3),
                 "long n": len(long_), "long recall": round(float(long_.pred.mean()), 3),
                 "misses that are short": f"{miss_short}/{fn} ({100 * miss_short / max(fn, 1):.0f}%)"})
print(pd.DataFrame(rows).to_string(index=False))
