# Split for the common comparison with LogLLM (added for this notebook, not the authors' code).
# Replaces the chronological 6:1:3 split with LogLLM's random 80/20 split (seed 42).
import os

import numpy as np
import pandas as pd

SPLIT_DIR = os.environ['COMMON_SPLIT_DIR']  # LogLLM's train.csv and test.csv


def cut_by_common_split(instances):
    pool = pd.read_csv(os.path.join(SPLIT_DIR, 'train.csv'), usecols=['BlockId'])
    test_ids = pd.read_csv(os.path.join(SPLIT_DIR, 'test.csv'), usecols=['BlockId'])['BlockId']
    dev_ids = set(pool.sample(frac=0.1, random_state=42)['BlockId'])  # validation = 10% of LogLLM's train
    train_ids = set(pool['BlockId']) - dev_ids
    by_id = {inst.id: inst for inst in instances}
    test = [by_id[b] for b in test_ids]  # every LogLLM test block, in test.csv order
    dev = [inst for inst in instances if inst.id in dev_ids]
    train = [inst for inst in instances if inst.id in train_ids]
    np.random.shuffle(train)  # cut_by_613 also shuffles the training blocks
    return train, dev, test
