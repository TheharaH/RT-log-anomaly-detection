# run_deeplog.py  (changes C1 to C9: faithful DeepLog log-key model on HDFS, through deep-loglizer)
import argparse
import json
import logging
import os
import sys
import time

p = argparse.ArgumentParser()
p.add_argument("--repo", default="deep-loglizer", help="path to the (patched) deep-loglizer folder")
p.add_argument("--data_dir", default="data/hdfs_deeplog")
p.add_argument("--out", required=True, help="results folder for this run, e.g. results/E1_seed42")
p.add_argument("--window_size", type=int, default=10)          # h = 10
p.add_argument("--topk", type=int, default=9)                  # g = 9
p.add_argument("--num_layers", type=int, default=2)            # L = 2
p.add_argument("--hidden_size", type=int, default=64)          # alpha = 64
p.add_argument("--num_directions", type=int, default=1)        # forward LSTM
p.add_argument("--one_hot", action="store_true", help="one-hot input as in the paper")
p.add_argument("--embedding_dim", type=int, default=32, help="only used without --one_hot")
p.add_argument("--learning_rate", type=float, default=0.001)   # not given in the paper
p.add_argument("--batch_size", type=int, default=1024)
p.add_argument("--max_epochs", type=int, default=300)
p.add_argument("--patience", type=int, default=10)
p.add_argument("--val_ratio", type=float, default=0.1)
p.add_argument("--test_chunk", type=int, default=50000)
p.add_argument("--test_normal_limit", type=int, default=0, help="quick tests only; 0 = all 553,366")
p.add_argument("--seed", type=int, default=42)
p.add_argument("--gpu", type=int, default=0, help="-1 = CPU")
p.add_argument("--pad", choices=["right", "left"], default="right",
               help="side on which short windows are padded; right = shipped, left = extra option O1")
args = p.parse_args()

# The key ids come from a Python set of strings, whose order depends on PYTHONHASHSEED. Fix it to the
# run seed (re-start this script once) so that the same seed always gives the same model.
if os.environ.get("PYTHONHASHSEED") != str(args.seed):
    os.environ["PYTHONHASHSEED"] = str(args.seed)
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, os.path.abspath(args.repo))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import deeplog_data as dd
from deeploglizer.common.dataloader import log_dataset
from deeploglizer.common.preprocess import FeatureExtractor
from deeploglizer.common.utils import seed_everything
from deeploglizer.models import LSTM

os.makedirs(args.out, exist_ok=True)
for h in logging.root.handlers[:]:
    logging.root.removeHandler(h)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(os.path.join(args.out, "run.log")), logging.StreamHandler()])
log = logging.info

seed_everything(args.seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

params = vars(args).copy()
params.update({"pythonhashseed": os.environ.get("PYTHONHASHSEED"), "torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
               "cuda_available": torch.cuda.is_available()})
json.dump(params, open(os.path.join(args.out, "params.json"), "w"), indent=2)
log(json.dumps(params))

# ---- data (C1): training files only until training has finished (check T2)
train, val, all_train = dd.load_train(args.data_dir, args.val_ratio, args.seed)
assert not dd.OPENED_TEST_FILES, "test files must not be opened before training"
log(f"train sessions {len(train)}, validation sessions {len(val)} (from hdfs_train only)")

ext = FeatureExtractor(label_type="next_log", feature_type="sequentials",
                       window_size=args.window_size, stride=1)
if args.pad == "left":
    assert "DEEPLOG-O1" in open(os.path.join(args.repo, "deeploglizer/common/preprocess.py")).read(), \
        "run scripts/apply_o1.py on the repo first"
ext.pad_side = args.pad
ext.fit(all_train)            # key dictionary from the 4,855 training sessions only
tr = ext.transform(train, datatype="train")
va = ext.transform(val, datatype="train")
meta = ext.meta_data
log(f"log keys known from training: {len(ext.log2id_train) - 2} (+ padding and unseen ids)")

# ---- model (C2, C3, C4)
embedding_dim = args.embedding_dim
if args.one_hot:
    meta["pretrain_matrix"] = torch.eye(meta["vocab_size"])      # one-hot vectors, frozen
    embedding_dim = meta["vocab_size"]
model = LSTM(meta_data=meta, hidden_size=args.hidden_size, num_layers=args.num_layers,
             num_directions=args.num_directions, window_size=args.window_size,
             embedding_dim=embedding_dim, model_save_path=args.out, topk=args.topk,
             freeze=args.one_hot, gpu=args.gpu, feature_type="sequentials", label_type="next_log")
log(model)
log(f"trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")

gen = torch.Generator().manual_seed(args.seed)
train_loader = DataLoader(log_dataset(tr, feature_type="sequentials"), batch_size=args.batch_size,
                          shuffle=True, generator=gen)
val_loader = DataLoader(log_dataset(va, feature_type="sequentials"), batch_size=4096, shuffle=False)
log(f"train windows {len(train_loader.dataset)}, validation windows {len(val_loader.dataset)}")

# ---- training (C5, C8)
history = model.fit(train_loader, val_loader, epoches=args.max_epochs,
                    learning_rate=args.learning_rate, patience=args.patience)
pd.DataFrame(history).to_csv(os.path.join(args.out, "history.csv"), index=False)
best = min(history, key=lambda r: r["val_loss"])
log(f"trained {len(history)} epochs in {model.time_tracker['train']:.0f}s; best validation epoch {best['epoch']}")

# ---- test in chunks (C6, C9): test files are opened only now
t0 = time.time()
items = dd.load_test(args.data_dir, args.test_normal_limit)
n_ab = sum(1 for _, _, l in items if l == 1)
log(f"test sessions {len(items)} ({len(items) - n_ab} normal, {n_ab} abnormal)")
max_g = max(10, args.topk)
rows = []
for ci, chunk in enumerate(dd.chunks(items, args.test_chunk)):
    ids = list(chunk.keys())
    labels = [chunk[s]["label"] for s in ids]
    te = ext.transform(chunk, datatype="test")
    loader = DataLoader(log_dataset(te, feature_type="sequentials"), batch_size=4096, shuffle=False)
    df = model.predict_ranks(loader, max_g=max_g)
    df["flag"] = (df["rank"] > args.topk).astype(int)
    sess = df.groupby("session_idx").agg(max_rank=("rank", "max"), n_flagged_windows=("flag", "sum"))
    assert len(sess) == len(ids) and sess.index.min() == 0 and sess.index.max() == len(ids) - 1
    out = pd.DataFrame({"session_id": ids, "label": labels,
                        "max_rank": sess["max_rank"].values,
                        "n_flagged_windows": sess["n_flagged_windows"].values})
    rows.append(out)
    log(f"chunk {ci + 1}: {len(ids)} sessions, {len(df)} windows")
    del te, loader, df

pred = pd.concat(rows, ignore_index=True)
pred.insert(2, "pred", (pred["max_rank"] > args.topk).astype(int))
pred_file = os.path.join(args.out, f"predictions_g{args.topk}.csv")
pred.to_csv(pred_file, index=False)
assert pred["session_id"].is_unique and len(pred) == len(items)
test_time = time.time() - t0

main = dd.session_metrics(pred["label"], pred["max_rank"], args.topk)
sweep = pd.DataFrame([dd.session_metrics(pred["label"], pred["max_rank"], g) for g in range(1, 11)])
sweep.to_csv(os.path.join(args.out, "sweep_g.csv"), index=False)
main.update({"train_seconds": model.time_tracker["train"], "test_seconds": test_time,
             "epochs_run": len(history), "best_val_epoch": best["epoch"],
             "test_sessions": len(items), "test_abnormal": n_ab})
json.dump(main, open(os.path.join(args.out, "metrics.json"), "w"), indent=2)

log("=" * 60)
log(f"RESULT g={args.topk}: TP={main['tp']} FP={main['fp']} FN={main['fn']} TN={main['tn']}")
log(f"precision {main['precision']:.4f}  recall {main['recall']:.4f}  F1 {main['f1']:.4f}")
log("paper (Table 4): FP 833, FN 619, precision 0.946, recall 0.959, F1 0.953 (text: about 96%)")
log(f"predictions saved to {pred_file}")
