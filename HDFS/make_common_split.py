"""Step 0 of the common HDFS evaluation: build the shared split files.

Reads LogLLM's train.csv and test.csv (made by hdfs-replication's
prepareData/session_window.py, random_state=42) and writes:

    common_test_blocks.csv   BlockId, Label   (115,013 rows, 3,453 anomalous expected)
    common_train_pool.csv    BlockId, Label   (460,048 rows, 13,385 anomalous expected)
    common_valid_blocks.csv  BlockId, Label   (10% of the pool, random_state=42)
    README.md                row counts and seeds

Usage:
    python make_common_split.py --train path/to/train.csv --test path/to/test.csv [--out ../common_split]
"""
import argparse
import os

import pandas as pd

EXPECTED = {
    "common_test_blocks.csv": (115013, 3453),
    "common_train_pool.csv": (460048, 13385),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True, help="LogLLM train.csv")
    ap.add_argument("--test", required=True, help="LogLLM test.csv")
    ap.add_argument("--out", default="../common_split", help="output folder")
    ap.add_argument("--valid-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    # Only BlockId and Label are needed; the Content column is large.
    test = pd.read_csv(args.test, usecols=["BlockId", "Label"])
    pool = pd.read_csv(args.train, usecols=["BlockId", "Label"])
    valid = pool.sample(frac=args.valid_frac, random_state=args.seed)

    assert not set(test["BlockId"]) & set(pool["BlockId"]), "train and test share blocks"

    files = {
        "common_test_blocks.csv": test,
        "common_train_pool.csv": pool,
        "common_valid_blocks.csv": valid,
    }
    lines = []
    for name, df in files.items():
        df.to_csv(os.path.join(args.out, name), index=False)
        n, a = len(df), int(df["Label"].sum())
        note = ""
        if name in EXPECTED and EXPECTED[name] != (n, a):
            note = "  <-- expected {} rows, {} anomalous".format(*EXPECTED[name])
        print("{}: {} rows, {} anomalous{}".format(name, n, a, note))
        lines.append("| {} | {:,} | {:,} |".format(name, n, a))

    readme = [
        "# Common HDFS split",
        "",
        "Built from LogLLM's train.csv / test.csv (hdfs-replication, prepareData/session_window.py,",
        "random 80/20 over all blocks, random_state=42). Labels are LogHub anomaly_label.csv (1 = anomaly).",
        "The validation slice is {:.0%} of the training pool, random_state={}.".format(args.valid_frac, args.seed),
        "",
        "| File | Rows | Anomalous |",
        "|---|---|---|",
    ] + lines
    with open(os.path.join(args.out, "README.md"), "w") as f:
        f.write("\n".join(readme) + "\n")
    print("written to", os.path.abspath(args.out))


if __name__ == "__main__":
    main()
