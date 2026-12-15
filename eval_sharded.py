"""Sharded version of eval.py: run one shard per GPU, then merge.

  python eval_sharded.py run   --shard 0 --num_shards 3 --gpu 0
  python eval_sharded.py merge --num_shards 3

Model, collator, prompt and answer parsing are identical to eval.py; only the
test set is split into contiguous shards and predictions are saved to disk.
"""
import argparse
import os
import re
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

ROOT_DIR = Path(__file__).parent

max_content_len = 100
max_seq_len = 128
dataset_name = os.environ.get('LOGLLM_DATASET', 'BGL')  # picks ft_model_<name> shipped with the repo
_default_csv = {'HDFS': str(ROOT_DIR.parent / 'LogLLM_data/HDFS_v1/test.csv'), 'BGL': str(ROOT_DIR.parent / 'LogLLM_data/BGL/test.csv')}
data_path = os.environ.get('LOGLLM_TEST_CSV', _default_csv.get(dataset_name, ''))
Bert_path = os.environ.get('LOGLLM_BERT', str(ROOT_DIR.parent / 'LLM_models/bert-base-uncased'))
Llama_path = os.environ.get('LOGLLM_LLAMA', str(ROOT_DIR.parent / 'LLM_models/Meta-Llama-3-8B'))
ft_path = os.path.join(ROOT_DIR, f'ft_model_{dataset_name}')
out_dir = ROOT_DIR / 'results' / dataset_name


def shard_range(n, shard, num_shards):
    bounds = np.linspace(0, n, num_shards + 1).astype(int)
    return bounds[shard], bounds[shard + 1]


def run(args):
    from model import LogLLM
    from customDataset import CustomDataset, CustomCollator

    device = torch.device('cuda:0')  # CUDA_VISIBLE_DEVICES selects the physical GPU
    dataset = CustomDataset(data_path)
    lo, hi = shard_range(len(dataset), args.shard, args.num_shards)
    if args.limit:
        hi = min(hi, lo + args.limit)
    subset = Subset(dataset, range(lo, hi))
    print(f'shard {args.shard}/{args.num_shards}: rows [{lo}, {hi}) of {len(dataset)}', flush=True)

    model = LogLLM(Bert_path, Llama_path, ft_path=ft_path, is_train_mode=False, device=device,
                   max_content_len=max_content_len, max_seq_len=max_seq_len)
    model.eval()
    collator = CustomCollator(model.Bert_tokenizer, max_seq_len=max_seq_len, max_content_len=max_content_len)
    dataloader = DataLoader(subset, batch_size=args.batch_size, collate_fn=collator,
                            num_workers=4, shuffle=False, drop_last=False)

    preds = []
    with torch.no_grad():
        for batch in tqdm(dataloader, mininterval=30):
            outputs_ids = model(batch['inputs'].to(device), batch['seq_positions'])
            for text in model.Llama_tokenizer.batch_decode(outputs_ids):
                match = re.search(r'normal|anomalous', text, re.IGNORECASE)
                if match:
                    preds.append(match.group())
                else:
                    print(f'error :{text}')
                    preds.append('')

    preds = np.array(preds)
    gt = dataset.get_label()[lo:hi]
    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = f'_limit{args.limit}' if args.limit else ''
    np.savez(out_dir / f'shard{args.shard}of{args.num_shards}{suffix}.npz', preds=preds, gt=gt, lo=lo, hi=hi)
    report(gt, preds)


def report(gt, preds_str):
    preds = np.zeros(len(preds_str), dtype=int)
    preds[preds_str == 'anomalous'] = 1
    print(f'Number of anomalous seqs: {(gt == 1).sum()}; number of normal seqs: {(gt == 0).sum()}')
    print(f'Number of detected anomalous seqs: {(preds == 1).sum()}; number of detected normal seqs: {(preds == 0).sum()}')
    print(f'Unparseable outputs: {(preds_str == "").sum()}')
    p = precision_score(gt, preds, average='binary', pos_label=1, zero_division=0)
    r = recall_score(gt, preds, average='binary', pos_label=1, zero_division=0)
    f = f1_score(gt, preds, average='binary', pos_label=1, zero_division=0)
    a = accuracy_score(gt, preds)
    print(f'precision: {p:.4f}, recall: {r:.4f}, f1: {f:.4f}, acc: {a:.4f}')
    return p, r, f, a


def merge(args):
    missing = [i for i in range(args.num_shards) if not (out_dir / f'shard{i}of{args.num_shards}.npz').exists()]
    if missing:
        print(f'Not finished yet: shard(s) {missing} still running. '
              f'{args.num_shards - len(missing)}/{args.num_shards} done. Try again later.')
        return
    parts =[np.load(out_dir / f'shard{i}of{args.num_shards}.npz', allow_pickle=True) for i in range(args.num_shards)]
    parts.sort(key=lambda d: int(d['lo']))
    preds = np.concatenate([d['preds'] for d in parts])
    gt = np.concatenate([d['gt'] for d in parts])
    print(f'Merged {len(parts)} shards, {len(gt)} test sequences from {data_path}')
    report(gt, preds)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['run', 'merge'])
    ap.add_argument('--shard', type=int, default=0)
    ap.add_argument('--num_shards', type=int, default=1)
    ap.add_argument('--batch_size', type=int, default=32)
    ap.add_argument('--limit', type=int, default=0, help='only first N rows of the shard (smoke test)')
    args = ap.parse_args()
    run(args) if args.mode == 'run' else merge(args)
