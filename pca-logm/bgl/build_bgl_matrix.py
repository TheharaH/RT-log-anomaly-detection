"""
Message count matrices for PCA (SOSP'09 method) on LogLLM's BGL windows.

The 2009 method needs (1) message types and (2) an identifier to group messages.
BGL has neither the system's source code nor an identifier, so:
  - message types come from Drain (drain3), the standard log parser, with the
    settings LogPAI's benchmark uses for BGL (depth 4, similarity 0.5, mask
    "core.<n>"). Templates are learned from training messages only; each test
    message is assigned to a training template with the same similarity rule
    Drain uses in training, or counted as "unseen" if none fits (last column).
  - messages are grouped by LogLLM's windows (100 consecutive lines), read from
    LogLLM's train.csv / test.csv (made by make_logllm_bgl_split.py).

Output, in the format of pca.PCATrain / offline.RunPCACommon:
  <out>/bgl_matrix_train.txt, <out>/bgl_matrix_test.txt   rows "123456 c1 ... cN %win_<part>_<i>"
  <out>/labels_train.csv, <out>/labels_test.csv           BlockId,Label (window id, 1 = anomalous)
  <out>/templates.tsv                                     column, template, training count
  <out>/matrix_report.txt                                 template and unseen-message statistics

usage: python build_bgl_matrix.py <folder with train.csv and test.csv> <output folder>
"""
import csv
import os
import sys
import time

from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

SPLITTER = ' ;-; '
csv.field_size_limit(2 ** 31 - 1)


def windows(path):
    with open(path, newline='', encoding='utf-8') as f:
        for row in csv.DictReader(f):
            yield row['Content'].split(SPLITTER), int(row['Label'])


def make_miner():
    cfg = TemplateMinerConfig()
    cfg.drain_depth = 4
    cfg.drain_sim_th = 0.5
    cfg.masking_instructions = [MaskingInstruction(r'core\.\d+', 'core')]
    cfg.profiling_enabled = False
    cfg.parametrize_numeric_tokens = True
    return TemplateMiner(config=cfg)


def main():
    in_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    miner = make_miner()

    # 1. learn templates from the training windows only
    train = []
    n_msg = 0
    for msgs, label in windows(os.path.join(in_dir, 'train.csv')):
        ids = [miner.add_log_message(m)['cluster_id'] for m in msgs]
        train.append((ids, label))
        n_msg += len(msgs)
    # final template of each message: clusters can merge templates as Drain sees more
    # lines, but the cluster id stays the same, so ids recorded above remain valid
    cluster_ids = sorted(c.cluster_id for c in miner.drain.clusters)
    col = {cid: j for j, cid in enumerate(cluster_ids)}
    unseen_col = len(cluster_ids)
    n_cols = unseen_col + 1
    print(f'training messages: {n_msg}; templates: {len(cluster_ids)} ({time.time() - t0:.0f} s)')

    def write(rows, part):
        with open(os.path.join(out_dir, f'bgl_matrix_{part}.txt'), 'w') as m, \
                open(os.path.join(out_dir, f'labels_{part}.csv'), 'w') as l:
            l.write('BlockId,Label\n')
            for i, (cols, label) in enumerate(rows):
                v = [0] * n_cols
                for c in cols:
                    v[c] += 1
                wid = f'win_{part}_{i:05d}'
                m.write('123456 ' + ' '.join(map(str, v)) + f' %{wid}\n')
                l.write(f'{wid},{label}\n')

    write([([col[c] for c in ids], label) for ids, label in train], 'train')

    # 2. map test messages to training templates (no new templates)
    test, unseen_msgs, test_msgs = [], 0, 0
    unseen_win = {0: 0, 1: 0}
    win_count = {0: 0, 1: 0}
    # Same rule as training: Drain's tree search with the training similarity
    # threshold (0.5) on the masked message, as Drain.add_log_message does, but
    # without creating or changing templates. (drain3's TemplateMiner.match()
    # demands a perfect match, similarity 1.0, which is stricter than training.)
    drain = miner.drain
    for msgs, label in windows(os.path.join(in_dir, 'test.csv')):
        cols, has_unseen = [], False
        for m in msgs:
            tokens = drain.get_content_as_tokens(miner.masker.mask(m))
            c = drain.tree_search(drain.root_node, tokens, drain.sim_th, False)
            if c is None:
                cols.append(unseen_col)
                unseen_msgs += 1
                has_unseen = True
            else:
                cols.append(col[c.cluster_id])
        test_msgs += len(msgs)
        test.append((cols, label))
        win_count[label] += 1
        unseen_win[label] += has_unseen
    write(test, 'test')

    with open(os.path.join(out_dir, 'templates.tsv'), 'w', encoding='utf-8') as f:
        f.write('column\tcluster_id\ttraining_count\ttemplate\n')
        for c in miner.drain.clusters:
            f.write(f'{col[c.cluster_id]}\t{c.cluster_id}\t{c.size}\t{c.get_template()}\n')
        f.write(f'{unseen_col}\t-\t0\t<unseen in training>\n')

    rep = (f'training windows: {len(train)} (anomalous {sum(l for _, l in train)}), messages {n_msg}\n'
           f'test windows:     {len(test)} (anomalous {win_count[1]}), messages {test_msgs}\n'
           f'templates (from training messages): {len(cluster_ids)}; matrix columns: {n_cols} (last = unseen)\n'
           f'test messages matching no training template: {unseen_msgs} ({100 * unseen_msgs / max(test_msgs, 1):.2f}%)\n'
           f'test windows with an unseen message: normal {unseen_win[0]} of {win_count[0]}, '
           f'anomalous {unseen_win[1]} of {win_count[1]}\n'
           f'time: {time.time() - t0:.0f} s\n')
    with open(os.path.join(out_dir, 'matrix_report.txt'), 'w') as f:
        f.write(rep)
    print(rep)


if __name__ == '__main__':
    main()
