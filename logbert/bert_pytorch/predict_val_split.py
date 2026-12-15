"""
Predict with a trained LogBERT model, choosing the threshold ratio r on 20% of the test blocks
and reporting precision / recall / F1 on the other 80%.

  1. test_normal / test_abnormal are split (by block = line) into a 20% validation part and an 80% test part
     (stratified, seeded, so normal and abnormal keep the same 20/80 proportion)
  2. the trained model does inference on all four parts (same method as predict_log.py)
  3. r is chosen on the 20% validation part only
  4. P / R / F1 are reported on the 80% test part with that r

predict_log.py is not changed; its Predictor class is reused.

Run from the HDFS folder (venv active):
  python ..\\bert_pytorch\\predict_log_val_split.py
"""
import argparse
import os
import pickle
import random
import sys
import time

import numpy as np
import torch

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from bert_pytorch.dataset import WordVocab
from bert_pytorch.dataset.utils import seed_everything
from bert_pytorch.predict_log import Predictor, compute_anomaly, find_best_threshold


def load(path, device):
    try:
        return torch.load(path, weights_only=False, map_location=device)
    except TypeError:  # older torch has no weights_only
        return torch.load(path, map_location=device)


def split_lines(path, val_frac, rng):
    with open(path, "r") as f:
        lines = f.readlines()
    idx = list(range(len(lines)))
    rng.shuffle(idx)
    n_val = int(len(lines) * val_frac)
    val_idx = set(idx[:n_val])
    val = [l for i, l in enumerate(lines) if i in val_idx]
    test = [l for i, l in enumerate(lines) if i not in val_idx]
    return val, test


def write_lines(path, lines):
    with open(path, "w") as f:
        f.writelines(lines)


def metrics(normal_res, abnormal_res, params, r):
    FP = compute_anomaly(normal_res, params, r)
    TP = compute_anomaly(abnormal_res, params, r)
    TN = len(normal_res) - FP
    FN = len(abnormal_res) - TP
    P = 100 * TP / (TP + FP) if TP + FP else 0.0
    R = 100 * TP / (TP + FN) if TP + FN else 0.0
    F1 = 2 * P * R / (P + R) if P + R else 0.0
    return TP, TN, FP, FN, P, R, F1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default="../output/hdfs_paper_data/",
                    help="folder with test_normal, test_abnormal (and vocab.pkl) of the paper split")
    ap.add_argument("--vocab", default=None, help="default: <data_dir>vocab.pkl")
    ap.add_argument("--model_dir", default="../output/hdfs/bert_layers2_both/")
    ap.add_argument("--min_len", type=int, default=10)
    ap.add_argument("--val_frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--num_workers", type=int, default=5)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    data_dir = args.data_dir if args.data_dir.endswith(("/", "\\")) else args.data_dir + "/"
    model_dir = args.model_dir if args.model_dir.endswith(("/", "\\")) else args.model_dir + "/"
    vocab_path = args.vocab or data_dir + "vocab.pkl"
    work_dir = data_dir + "valsplit/"
    os.makedirs(work_dir, exist_ok=True)

    seed_everything(args.seed)
    rng = random.Random(args.seed)

    # 1. split the test files
    vn, tn = split_lines(data_dir + "test_normal", args.val_frac, rng)
    va, ta = split_lines(data_dir + "test_abnormal", args.val_frac, rng)
    write_lines(work_dir + "val_normal", vn)
    write_lines(work_dir + "val_abnormal", va)
    write_lines(work_dir + "test_normal", tn)
    write_lines(work_dir + "test_abnormal", ta)
    print("blocks  validation: normal {}, abnormal {}  |  test: normal {}, abnormal {}".format(
        len(vn), len(va), len(tn), len(ta)))

    # 2. options (same as the model's parameters.txt)
    options = dict(device=args.device, output_dir=work_dir, model_dir=model_dir,
                   model_path=model_dir + "best_bert.pth", vocab_path=vocab_path,
                   window_size=128, adaptive_window=True, seq_len=512, corpus_lines=None,
                   on_memory=True, batch_size=args.batch_size, num_workers=args.num_workers,
                   num_candidates=6, gaussian_mean=0, gaussian_std=1, is_logkey=True, is_time=False,
                   scale_path=None, hypersphere_loss=True, hypersphere_loss_test=True,
                   test_ratio=1, mask_ratio=0.65, min_len=args.min_len)
    pred = Predictor(options)

    model = load(options["model_path"], args.device)
    model.to(args.device)
    model.eval()
    vocab = WordVocab.load_vocab(vocab_path)
    n_emb = model.bert.embedding.token.num_embeddings
    if n_emb != len(vocab):
        sys.exit("vocab mismatch: model has {} tokens, {} has {}. Use the vocab.pkl of the data the "
                 "model was trained on (--vocab).".format(n_emb, vocab_path, len(vocab)))

    c = load(model_dir + "best_center.pt", args.device)
    pred.center, pred.radius = c["center"], c["radius"]
    params = {"is_logkey": True, "is_time": False, "hypersphere_loss": True, "hypersphere_loss_test": True}

    # 3. inference on the four parts (helper returns (results, cls) or (results, cls, line_idx))
    start = time.time()
    res = {}
    for name in ("val_normal", "val_abnormal", "test_normal", "test_abnormal"):
        print(name, "predicting")
        res[name] = pred.helper(model, work_dir, name, vocab, None, None)[0]
        print("{}: {} sequences".format(name, len(res[name])))
    with open(work_dir + "valsplit_results.pkl", "wb") as f:
        pickle.dump(res, f)

    # 4. choose r on the validation part
    best = find_best_threshold(res["val_normal"], res["val_abnormal"], params,
                               np.arange(10), np.arange(0, 1, 0.1))
    r = best[1]
    print("=" * 60)
    print("threshold ratio r chosen on the {:.0f}% validation part: {}".format(args.val_frac * 100, r))
    print("validation   TP: {}, TN: {}, FP: {}, FN: {}, P: {:.2f}%, R: {:.2f}%, F1: {:.2f}%".format(
        *metrics(res["val_normal"], res["val_abnormal"], params, r)))

    # 5. report on the held-out part
    TP, TN, FP, FN, P, R, F1 = metrics(res["test_normal"], res["test_abnormal"], params, r)
    print("held-out {:.0f}% test (r = {})".format(100 - args.val_frac * 100, r))
    print("TP: {}, TN: {}, FP: {}, FN: {}".format(TP, TN, FP, FN))
    print("Precision: {:.2f}%, Recall: {:.2f}%, F1-measure: {:.2f}%".format(P, R, F1))
    print("elapsed_time: {:.0f}s".format(time.time() - start))