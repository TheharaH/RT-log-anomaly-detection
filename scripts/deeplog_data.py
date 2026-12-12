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
