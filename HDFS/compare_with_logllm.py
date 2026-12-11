"""Compare LogBERT and LogLLM on the common HDFS test set, block by block.

Usage:
    python compare_with_logllm.py \
        --logbert ../output/hdfs/bert/logbert_common_predictions.csv \
        --logllm  path/to/logllm_common_predictions.csv

Both files need BlockId, label and prediction columns. Labels and predictions may be
0/1 or text (normal / anomalous / anomaly).
"""
import argparse

import pandas as pd


def to_int(x):
    if isinstance(x, str):
        x = x.strip().lower()
        if x in ("anomalous", "anomaly", "abnormal"):
            return 1
        if x == "normal":
            return 0
        return int(float(x))
    return int(x)


def metrics(label, pred):
    tp = int(((label == 1) & (pred == 1)).sum())
    fp = int(((label == 0) & (pred == 1)).sum())
    tn = int(((label == 0) & (pred == 0)).sum())
    fn = int(((label == 1) & (pred == 0)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return tp, fp, tn, fn, p, r, f1


def load(path, name):
    df = pd.read_csv(path)
    df = df[["BlockId", "label", "prediction"]].copy()
    df["label"] = df["label"].apply(to_int)
    df["prediction"] = df["prediction"].apply(to_int)
    assert df["BlockId"].is_unique, name + ": duplicate BlockIds"
    return df.rename(columns={"label": "label_" + name, "prediction": name})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--logbert", required=True)
    ap.add_argument("--logllm", required=True)
    args = ap.parse_args()

    bert = load(args.logbert, "logbert")
    llm = load(args.logllm, "logllm")
    df = bert.merge(llm, on="BlockId", how="outer", indicator=True)

    only_bert = int((df["_merge"] == "left_only").sum())
    only_llm = int((df["_merge"] == "right_only").sum())
    print("blocks: LogBERT {:,}, LogLLM {:,}, in both {:,}".format(
        len(bert), len(llm), int((df["_merge"] == "both").sum())))
    if only_bert or only_llm:
        print("WARNING: test sets differ ({} only in LogBERT, {} only in LogLLM)".format(only_bert, only_llm))
    df = df[df["_merge"] == "both"]

    mismatched = int((df["label_logbert"] != df["label_logllm"]).sum())
    if mismatched:
        print("WARNING: {} blocks have different labels in the two files".format(mismatched))
    label = df["label_logllm"]

    print()
    print("{:<8} {:>6} {:>6} {:>8} {:>6} {:>9} {:>7} {:>7}".format(
        "Model", "TP", "FP", "TN", "FN", "Precision", "Recall", "F1"))
    for name in ("logbert", "logllm"):
        tp, fp, tn, fn, p, r, f1 = metrics(label, df[name])
        print("{:<8} {:>6,} {:>6,} {:>8,} {:>6,} {:>9.4f} {:>7.4f} {:>7.4f}".format(
            name, tp, fp, tn, fn, p, r, f1))

    bert_ok = df["logbert"] == label
    llm_ok = df["logllm"] == label
    print()
    print("Agreement on {:,} blocks:".format(len(df)))
    print("  both correct       {:>8,}".format(int((bert_ok & llm_ok).sum())))
    print("  only LogBERT right {:>8,}".format(int((bert_ok & ~llm_ok).sum())))
    print("  only LogLLM right  {:>8,}".format(int((~bert_ok & llm_ok).sum())))
    print("  both wrong         {:>8,}".format(int((~bert_ok & ~llm_ok).sum())))

    anom = label == 1
    print()
    print("On the {:,} anomalous blocks: LogBERT caught {:,}, LogLLM caught {:,}, both {:,}".format(
        int(anom.sum()), int((anom & (df["logbert"] == 1)).sum()),
        int((anom & (df["logllm"] == 1)).sum()),
        int((anom & (df["logbert"] == 1) & (df["logllm"] == 1)).sum())))

    out = "logbert_vs_logllm_blocks.csv"
    df.drop(columns=["_merge", "label_logbert"]).rename(columns={"label_logllm": "label"}).to_csv(out, index=False)
    print("\nper-block comparison saved to", out)


if __name__ == "__main__":
    main()
