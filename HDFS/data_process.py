import sys
sys.path.append('../')

import os
import re
import json
import pandas as pd
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from logparser import Spell, Drain

# get [log key, delta time] as input for deeplog
# Folder holding HDFS.log and anomaly_label.csv (LogHub HDFS_v1).
# Set the HDFS_INPUT_DIR environment variable to override it on another machine.
input_dir  = os.environ.get("HDFS_INPUT_DIR", r'D:\4th year\Research Trends\project\data')
output_dir = '../output/hdfs/'  # The output directory of parsing results
# Folder holding the shared split files (common_train_pool.csv, common_valid_blocks.csv,
# common_test_blocks.csv) from the common HDFS evaluation. Override with COMMON_SPLIT_DIR.
common_split_dir = os.environ.get("COMMON_SPLIT_DIR", '../common_split/')
log_file   = "HDFS.log"  # The input log file name

log_structured_file = output_dir + log_file + "_structured.csv"
log_templates_file = output_dir + log_file + "_templates.csv"
log_sequence_file = output_dir + "hdfs_sequence.csv"

def mapping():
    log_temp = pd.read_csv(log_templates_file)
    log_temp.sort_values(by = ["Occurrences"], ascending=False, inplace=True)
    log_temp_dict = {event: idx+1 for idx , event in enumerate(list(log_temp["EventId"])) }
    print(log_temp_dict)
    with open (output_dir + "hdfs_log_templates.json", "w") as f:
        json.dump(log_temp_dict, f)


def parser(input_dir, output_dir, log_file, log_format, type='drain'):
    if type == 'spell':
        tau        = 0.5  # Message type threshold (default: 0.5)
        regex      = [
            "(/[-\w]+)+", #replace file path with *
            "(?<=blk_)[-\d]+" #replace block_id with *

        ]  # Regular expression list for optional preprocessing (default: [])

        parser = Spell.LogParser(indir=input_dir, outdir=output_dir, log_format=log_format, tau=tau, rex=regex, keep_para=False)
        parser.parse(log_file)

    elif type == 'drain':
        regex = [
            r"(?<=blk_)[-\d]+", # block_id
            r'\d+\.\d+\.\d+\.\d+',  # IP
            r"(/[-\w]+)+",  # file path
            #r'(?<=[^A-Za-z0-9])(\-?\+?\d+)(?=[^A-Za-z0-9])|[0-9]+$',  # Numbers
        ]
        # the hyper parameter is set according to http://jmzhu.logpai.com/pub/pjhe_icws2017.pdf
        st = 0.5  # Similarity threshold
        depth = 5  # Depth of all leaf nodes


        parser = Drain.LogParser(log_format, indir=input_dir, outdir=output_dir, depth=depth, st=st, rex=regex, keep_para=False)
        parser.parse(log_file)


def hdfs_sampling(log_file, window='session'):
    assert window == 'session', "Only window=session is supported for HDFS dataset."
    print("Loading", log_file)
    df = pd.read_csv(log_file, engine='c',
            na_filter=False, memory_map=True, dtype={'Date':object, "Time": object})

    with open(output_dir + "hdfs_log_templates.json", "r") as f:
        event_num = json.load(f)
    df["EventId"] = df["EventId"].apply(lambda x: event_num.get(x, -1))

    data_dict = defaultdict(list) #preserve insertion order of items
    for idx, row in tqdm(df.iterrows()):
        blkId_list = re.findall(r'(blk_-?\d+)', row['Content'])
        blkId_set = set(blkId_list)
        for blk_Id in blkId_set:
            data_dict[blk_Id].append(row["EventId"])

    data_df = pd.DataFrame(list(data_dict.items()), columns=['BlockId', 'EventSequence'])
    data_df.to_csv(log_sequence_file, index=None)
    print("hdfs sampling done")


def _label_to_int(x):
    """Shared split labels may be 0/1 (LogLLM's train/test.csv) or Normal/Anomaly (LogHub)."""
    if isinstance(x, str):
        x = x.strip()
        if x.lower() in ("anomaly", "anomalous", "abnormal"):
            return 1
        if x.lower() == "normal":
            return 0
        return int(float(x))
    return int(x)


def generate_train_test(hdfs_sequence_file, n=4855, train_seed=20):
    """Write LogBERT's input files from the shared split of the common HDFS evaluation.

    train          : n normal blocks from the training pool, excluding the validation slice
    valid_normal   : normal blocks of the validation slice   (threshold selection only)
    valid_abnormal : anomalous blocks of the validation slice (threshold selection only)
    test_normal    : normal blocks of the common test set    (111,560 expected)
    test_abnormal  : anomalous blocks of the common test set  (3,453 expected)

    Labels come from the shared split files (LogHub anomaly_label.csv, as LogLLM used).
    Every file except train also gets a <name>_ids file with one BlockId per line,
    in the same order, so predictions can be saved per block.
    """
    pool = pd.read_csv(os.path.join(common_split_dir, "common_train_pool.csv"))
    valid = pd.read_csv(os.path.join(common_split_dir, "common_valid_blocks.csv"))
    test = pd.read_csv(os.path.join(common_split_dir, "common_test_blocks.csv"))
    for df in (pool, valid, test):
        df["Label"] = df["Label"].apply(_label_to_int)

    seq = pd.read_csv(hdfs_sequence_file)[["BlockId", "EventSequence"]]

    # sanity checks on the split itself
    assert not set(test["BlockId"]) & set(pool["BlockId"]), "test blocks overlap the training pool"
    assert set(valid["BlockId"]) <= set(pool["BlockId"]), "validation slice must come from the training pool"

    def join(df, name):
        out = df.merge(seq, on="BlockId", how="left")
        missing = out["EventSequence"].isna().sum()
        print("{0}: {1} blocks, {2} anomalous, {3} missing from hdfs_sequence.csv".format(
            name, len(out), int(out["Label"].sum()), missing))
        return out

    test = join(test, "common test")
    valid = join(valid, "validation slice")
    pool = join(pool, "training pool")

    # Test blocks must all be scored: a missing test block would break the 115,013 rule.
    assert test["EventSequence"].notna().all(), "some common test blocks have no event sequence"
    valid = valid[valid["EventSequence"].notna()]

    # training data: normal blocks from the pool, never from the validation slice or test set
    train_candidates = pool[(pool["Label"] == 0)
                            & (~pool["BlockId"].isin(valid["BlockId"]))
                            & pool["EventSequence"].notna()]
    train_candidates = train_candidates.sample(frac=1, random_state=train_seed)  # shuffle normal data
    train = train_candidates.iloc[:n]
    print("training size {0} (normal only, seed {1})".format(len(train), train_seed))

    df_to_file(train["EventSequence"], output_dir + "train")
    write_split(valid[valid["Label"] == 0], output_dir + "valid_normal")
    write_split(valid[valid["Label"] == 1], output_dir + "valid_abnormal")
    write_split(test[test["Label"] == 0], output_dir + "test_normal")
    write_split(test[test["Label"] == 1], output_dir + "test_abnormal")
    print("test normal {0}, test abnormal {1}, total {2}".format(
        int((test["Label"] == 0).sum()), int((test["Label"] == 1).sum()), len(test)))
    print("generate train / valid / test data done")


def write_split(df, file_name):
    """Write the event sequences and a matching <file_name>_ids file (one BlockId per line)."""
    df_to_file(df["EventSequence"], file_name)
    with open(file_name + "_ids", 'w') as f:
        for blk in df["BlockId"]:
            f.write(str(blk) + '\n')


def df_to_file(df, file_name):
    with open(file_name, 'w') as f:
        for _, row in df.items():
            f.write(' '.join([str(ele) for ele in eval(row)]))
            f.write('\n')


if __name__ == "__main__":
    import argparse
    arg_parser = argparse.ArgumentParser()
    arg_parser.add_argument("--skip-parse", action="store_true",
                            help="reuse an existing hdfs_sequence.csv and only rewrite the split files")
    args = arg_parser.parse_args()

    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    if not args.skip_parse:
        # 1. parse HDFS log
        log_format = '<Date> <Time> <Pid> <Level> <Component>: <Content>'  # HDFS log format
        parser(input_dir, output_dir, log_file, log_format, 'drain')
        mapping()
        hdfs_sampling(log_structured_file)
    # 2. train / valid / test files from the shared split (same size as the paper: 4,855)
    generate_train_test(log_sequence_file, n=4855)
