# Kaggle rebuild for check T9 (4 cells, about 5 minutes in total)

Before cell 1: Accelerator = GPU T4 x2, Internet = On.

## Cell 1 (about 1 minute): code and data
```python
%cd /kaggle/working
!git clone https://github.com/logpai/deep-loglizer
!cd deep-loglizer && git checkout 1069a1e
!git clone --depth 1 https://github.com/wuyifan18/DeepLog data_src/wuyifan18_DeepLog
!mkdir -p data/hdfs_deeplog && cp data_src/wuyifan18_DeepLog/data/hdfs_* data/hdfs_deeplog/
!wc -l data/hdfs_deeplog/*
```
Expected last lines: 4854 hdfs_train, 553365 hdfs_test_normal, 16837 hdfs_test_abnormal (the last line of each file has no newline).

## Cell 2 (about 10 seconds): write the four scripts
```
%%bash
cd /kaggle/working
mkdir -p scripts results
cat > scripts/deeplog_data.py <<'PYEOF'
# deeplog_data.py  (change C1)
# Loader and metrics for the DeepLog authors' HDFS key-sequence files.
#   hdfs_train          4,855 normal sessions   (training)
#   hdfs_test_normal  553,366 normal sessions   (test)
#   hdfs_test_abnormal 16,838 abnormal sessions (test)
# One line = one session = space-separated log key ids.
import os
import random

import numpy as np

EXPECTED = {"hdfs_train": 4855, "hdfs_test_normal": 553366, "hdfs_test_abnormal": 16838}

# Check T2: this list stays empty until a test file is opened, which happens only after training.
OPENED_TEST_FILES = []


def _read(path, prefix, label, limit=0):
    items = []
    with open(path) as f:
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            if line.strip():
                items.append((f"{prefix}_{i}", line.split(), label))
    return items


def load_train(data_dir, val_ratio=0.1, seed=42):
    # Returns (train, validation, all_train) as {session_id: {"templates": [...], "label": 0}}.
    # Validation sessions are a random part of the TRAINING file, so no test data is involved.
    items = _read(os.path.join(data_dir, "hdfs_train"), "train", 0)
    assert len(items) == EXPECTED["hdfs_train"], f"hdfs_train has {len(items)} sessions"
    idx = list(range(len(items)))
    random.Random(seed).shuffle(idx)
    val_idx = set(idx[: int(round(val_ratio * len(items)))])
    train, val = {}, {}
    for j, (sid, templates, label) in enumerate(items):
        (val if j in val_idx else train)[sid] = {"templates": templates, "label": label}
    all_train = dict(train)
    all_train.update(val)
    return train, val, all_train


def load_test(data_dir, normal_limit=0):
    # Returns a list of (session_id, templates, label). normal_limit > 0 is for quick tests only.
    OPENED_TEST_FILES.extend(["hdfs_test_normal", "hdfs_test_abnormal"])
    normal = _read(os.path.join(data_dir, "hdfs_test_normal"), "normal", 0, normal_limit)
    abnormal = _read(os.path.join(data_dir, "hdfs_test_abnormal"), "abnormal", 1)
    if not normal_limit:
        assert len(normal) == EXPECTED["hdfs_test_normal"], f"hdfs_test_normal has {len(normal)} sessions"
    assert len(abnormal) == EXPECTED["hdfs_test_abnormal"], f"hdfs_test_abnormal has {len(abnormal)} sessions"
    return normal + abnormal


def chunks(items, size):
    for start in range(0, len(items), size):
        yield {sid: {"templates": t, "label": l} for sid, t, l in items[start:start + size]}


def session_metrics(labels, max_rank, g):
    # A session is flagged when its worst key is NOT in the top g, i.e. max_rank > g.
    y = (np.asarray(labels) > 0).astype(int)
    pred = (np.asarray(max_rank) > g).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"g": g, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": precision, "recall": recall, "f1": f1}
PYEOF
cat > scripts/apply_fixes.py <<'PYEOF'
# apply_fixes.py  (changes C5, C6, C7, C8, C9)
# Edits deep-loglizer's base_model.py so that it follows the DeepLog paper.
# Every edited place is marked "DEEPLOG-FIX Cn". The script refuses to run twice and checks its anchors.
#
# Usage:  python scripts/apply_fixes.py deep-loglizer/deeploglizer/models/base_model.py
import py_compile
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "deep-loglizer/deeploglizer/models/base_model.py"
src = open(path).read()
assert "DEEPLOG-FIX" not in src, "base_model.py is already patched"
lines = src.split("\n")


def find(prefix):
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    assert len(hits) == 1, f"expected exactly one line starting with {prefix!r}, found {len(hits)}"
    return hits[0]


i_class = find("class ForcastBasedModel(")
i_eval = find("    def __evaluate_next_log(")
i_inp = find("    def __input2device(")
i_fit = find("    def fit(")
assert i_class < i_eval < i_inp < i_fit, "unexpected file layout"

HELPER = r'''def compute_ranks(y_pred, labels, max_g):
    # DEEPLOG-FIX C6: rank of the true next key among the model's predictions (1 = most likely).
    # max_g + 1 means "not in the top max_g". An unseen key (id 1) cannot be predicted by the
    # model, so it is always ranked max_g + 1 (flagged), as in DeepLog.
    labels = labels.view(-1)
    top = torch.topk(y_pred, max_g, dim=1).indices
    hit = top == labels.view(-1, 1)
    miss = torch.full_like(labels, max_g + 1)
    rank = torch.where(hit.any(dim=1), hit.float().argmax(dim=1) + 1, miss)
    return torch.where(labels == 1, miss, rank)

'''

NEW_EVAL = r'''    def predict_ranks(self, loader, max_g=10):
        # DEEPLOG-FIX C6/C9: one row per window with the rank of the true next key.
        self.eval()
        store = defaultdict(list)
        with torch.no_grad():
            for batch_input in loader:
                batch = self.__input2device(batch_input)
                y_pred = self.forward(batch)["y_pred"]
                rank = compute_ranks(y_pred, batch["window_labels"].long(), max_g)
                store["session_idx"].append(batch["session_idx"].cpu().numpy().reshape(-1))
                store["window_anomalies"].append(batch["window_anomalies"].cpu().numpy().reshape(-1))
                store["rank"].append(rank.cpu().numpy().reshape(-1))
        return pd.DataFrame({k: np.concatenate(v) for k, v in store.items()})

    def __evaluate_next_log(self, test_loader, dtype="test"):
        # DEEPLOG-FIX C6/C7: report ONLY the fixed g (self.topk). The original code tried
        # k = 1..topk and returned the best F1 using the test labels, and printed a wrong "top-k acc".
        g = self.topk
        start = time.time()
        df = self.predict_ranks(test_loader, max_g=g)
        sess = df.groupby("session_idx").agg(label=("window_anomalies", "max"), max_rank=("rank", "max"))
        y = (sess["label"].values > 0).astype(int)
        pred = (sess["max_rank"].values > g).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        pc = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * pc * rc / (pc + rc) if pc + rc else 0.0
        self.time_tracker["test"] = time.time() - start
        results = {"g": g, "f1": f1, "rc": rc, "pc": pc, "tp": tp, "fp": fp, "fn": fn, "tn": tn}
        logging.info({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in results.items()})
        return results

'''

NEW_FIT = r'''    def __validation_loss(self, loader):
        self.eval()
        total, count = 0.0, 0
        with torch.no_grad():
            for batch_input in loader:
                batch = self.__input2device(batch_input)
                n = len(batch["window_labels"])
                total += self.forward(batch)["loss"].item() * n
                count += n
        return total / count

    def fit(self, train_loader, val_loader=None, epoches=300, learning_rate=1.0e-3, patience=10):
        # DEEPLOG-FIX C5: no test data here. Training stops on the loss of a validation set made of
        # normal TRAINING sessions, and the model from the best validation epoch is kept.
        # DEEPLOG-FIX C8: the Adam optimizer is created once, not at the start of every epoch.
        self.to(self.device)
        optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        logging.info("Start training on {} batches with {}.".format(len(train_loader), self.device))
        history, best_val, best_epoch, worse = [], float("inf"), 0, 0
        for epoch in range(1, epoches + 1):
            start = time.time()
            self.train()
            total, batches = 0.0, 0
            for batch_input in train_loader:
                loss = self.forward(self.__input2device(batch_input))["loss"]
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
                total += loss.item()
                batches += 1
            row = {"epoch": epoch, "train_loss": total / batches, "seconds": time.time() - start}
            if val_loader is not None:
                row["val_loss"] = self.__validation_loss(val_loader)
                ranks = self.predict_ranks(val_loader, max_g=self.topk)["rank"]
                row["val_top_g_hit"] = float((ranks <= self.topk).mean())
            history.append(row)
            logging.info({k: (round(v, 5) if isinstance(v, float) else v) for k, v in row.items()})
            if val_loader is None:
                self.save_model()
            elif row["val_loss"] < best_val - 1e-6:
                best_val, best_epoch, worse = row["val_loss"], epoch, 0
                self.save_model()
            else:
                worse += 1
                if worse >= patience:
                    logging.info("Early stop at epoch {} (best validation epoch {}).".format(epoch, best_epoch))
                    break
        self.time_tracker["train"] = sum(r["seconds"] for r in history)
        if val_loader is not None:
            self.load_model(self.model_save_file)
        return history
'''

new_lines = (
    lines[:i_class]
    + HELPER.split("\n")
    + lines[i_class:i_eval]
    + NEW_EVAL.split("\n")
    + lines[i_inp:i_fit]
    + NEW_FIT.split("\n")
)
open(path, "w").write("\n".join(new_lines))
py_compile.compile(path, doraise=True)
print("Patched and compiled OK:", path)
print("Marked places:", open(path).read().count("DEEPLOG-FIX"))
PYEOF
cat > scripts/run_deeplog.py <<'PYEOF'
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
args = p.parse_args()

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
params.update({"torch": torch.__version__, "numpy": np.__version__, "pandas": pd.__version__,
               "cuda_available": torch.cuda.is_available()})
json.dump(params, open(os.path.join(args.out, "params.json"), "w"), indent=2)
log(json.dumps(params))

# ---- data (C1): training files only until training has finished (check T2)
train, val, all_train = dd.load_train(args.data_dir, args.val_ratio, args.seed)
assert not dd.OPENED_TEST_FILES, "test files must not be opened before training"
log(f"train sessions {len(train)}, validation sessions {len(val)} (from hdfs_train only)")

ext = FeatureExtractor(label_type="next_log", feature_type="sequentials",
                       window_size=args.window_size, stride=1)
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
PYEOF
cat > scripts/unit_checks.py <<'PYEOF'
# unit_checks.py  (checks T3 to T6 from the plan, on tiny hand-made examples)
import logging
import os
import sys

repo = sys.argv[1] if len(sys.argv) > 1 else "deep-loglizer"
sys.path.insert(0, os.path.abspath(repo))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
logging.basicConfig(level=logging.WARNING)

import torch

import deeplog_data as dd
from deeploglizer.common.preprocess import FeatureExtractor
from deeploglizer.models import LSTM
from deeploglizer.models.base_model import compute_ranks

# ---- T4: windows
train = {"a": {"templates": list("ABCDEFGHIJKL"), "label": 0}}
test = {"long": {"templates": list("ABCDEFGHIJKL"), "label": 0},
        "short": {"templates": list("ABC"), "label": 1},
        "unseen": {"templates": list("ABCDEFGHIJKZ"), "label": 1}}
ext = FeatureExtractor(label_type="next_log", feature_type="sequentials", window_size=10, stride=1)
ext.fit_transform(train)
out = ext.transform(test, datatype="test")
assert len(out["long"]["windows"]) == 3, "12-key session should give 3 windows"
assert len(out["short"]["windows"]) == 1, "3-key session should give 1 window"
assert out["unseen"]["window_labels"][1] == 1, "an unseen next key must get id 1"
assert out["long"]["window_labels"][0] == ext.log2id_train["K"], "first window must predict the 11th key"
print("T4 OK  windows: 12-key session -> 3, 3-key session -> 1, unseen key -> id 1")

# ---- T5: top-g logic
probs = torch.zeros(1, 16)
order = list(range(2, 16))                       # classes 2..15, from most to least likely
for rank_pos, cls in enumerate(order):
    probs[0, cls] = 1.0 - 0.05 * rank_pos        # strictly decreasing
probs[0, 0] = 0.0
probs[0, 1] = 0.0
tenth = order[9]
r_tenth = compute_ranks(probs, torch.tensor([tenth]), 10).item()
r_far = compute_ranks(probs, torch.tensor([order[12]]), 10).item()
r_unseen = compute_ranks(probs, torch.tensor([1]), 10).item()
assert (r_tenth, r_far, r_unseen) == (10, 11, 11), (r_tenth, r_far, r_unseen)
assert r_tenth > 9 and not r_tenth > 10, "rank 10 is flagged at g=9 and not at g=10"
print("T5 OK  rank-10 key flagged at g=9, not at g=10; far key and unseen key always flagged")

# ---- T6: metrics by hand (labels 0,0,1,1 ; max_rank 2,11,11,4 ; g=9 -> pred 0,1,1,0)
m = dd.session_metrics([0, 0, 1, 1], [2, 11, 11, 4], 9)
assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (1, 1, 1, 1)
assert abs(m["precision"] - 0.5) < 1e-9 and abs(m["recall"] - 0.5) < 1e-9 and abs(m["f1"] - 0.5) < 1e-9
print("T6 OK  TP/FP/FN/TN = 1/1/1/1, precision = recall = F1 = 0.5")

# ---- T3: model shape
meta = {"num_labels": 16, "vocab_size": 16, "pretrain_matrix": torch.eye(16)}
model = LSTM(meta_data=meta, hidden_size=64, num_layers=2, num_directions=1, window_size=10,
             embedding_dim=16, model_save_path="./unit_tmp", topk=9, freeze=True, gpu=-1,
             feature_type="sequentials", label_type="next_log")
assert model.rnn.bidirectional is False and model.rnn.hidden_size == 64 and model.rnn.num_layers == 2
emb = model.embedder.embedding_layer.weight
assert (not emb.requires_grad) and torch.equal(emb, torch.eye(16))
print("T3 OK  LSTM: 2 layers, 64 units, one direction, frozen one-hot input of size 16")
print("ALL UNIT CHECKS PASSED")
PYEOF
ls -la scripts
```

## Cell 3 (about 30 seconds): patch deep-loglizer and run the unit checks
```python
%cd /kaggle/working
!python scripts/apply_fixes.py deep-loglizer/deeploglizer/models/base_model.py
!python scripts/unit_checks.py deep-loglizer 2>&1 | grep -v -i 'warn\|super().__init__'
```

## Cell 4 (about 2 minutes): T9, repeat seed 42
```python
%cd /kaggle/working
!python scripts/run_deeplog.py --out results/T9_repeat_seed42 --one_hot --seed 42 --gpu 0 2>&1 | grep "RESULT\|precision"
import json
m = json.load(open("results/T9_repeat_seed42/metrics.json"))
first = dict(tp=12250, fp=730, fn=4588, tn=552636)
print("this run :", {k: m[k] for k in first}, "F1", round(m["f1"], 4))
print("first run:", first, "F1 0.8217")
print("T9:", "SAME" if all(m[k] == first[k] for k in first) else "DIFFERENT (check F1 to the third decimal: 0.8217)")
```
