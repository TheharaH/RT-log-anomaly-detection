"""
Rebuild LogLLM's BGL train.csv / test.csv from LogHub's BGL.log.

This follows LogLLM's prepareData/sliding_window.py and prepareData/helper.py
(branch hdfs-replication) step by step, so the output is LogLLM's split:
  1. structure_log: split each line with the BGL log format regex; lines that do
     not match are dropped (as in LogLLM's log_to_dataframe).
     The structured log is written to CSV and read back, as LogLLM does.
  2. Label = 1 if the line's alert tag is not "-", else 0.
  3. Chronological split: the first 80% of lines are training, the rest test.
  4. Fixed windows of 100 consecutive lines, step 100 (the last window of each
     part may be shorter). A window is anomalous if any line in it is.
  5. Content of a window = its messages joined with " ;-; ".

No randomness is involved, so the result is the same split LogLLM's paper uses
(Table I: train 37,708 windows / 4,009 anomalous, test 9,427 / 817).

usage: python make_logllm_bgl_split.py <folder with BGL.log> <output folder>
"""
import os
import re
import sys
import time

import pandas as pd

LOG_FORMAT = '<Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content>'
WINDOW, STEP, TRAIN_RATIO, SPLITTER = 100, 100, 0.8, ' ;-; '


def generate_logformat_regex(logformat):
    # same as LogLLM helper.generate_logformat_regex
    headers = []
    splitters = re.split(r'(<[^<>]+>)', logformat)
    regex = ''
    for k in range(len(splitters)):
        if k % 2 == 0:
            regex += re.sub(' +', '\\\\s+', splitters[k])
        else:
            header = splitters[k].strip('<').strip('>')
            regex += '(?P<%s>.*?)' % header
            headers.append(header)
    return headers, re.compile('^' + regex + '$')


def log_to_dataframe(log_file, regex, headers):
    # same as LogLLM helper.log_to_dataframe (end_line=None): non-matching lines are skipped
    rows, total = [], 0
    with open(log_file, 'r', encoding='latin-1') as fin:
        for line in fin:
            total += 1
            m = regex.search(line.strip())
            if m is None:
                continue
            rows.append([m.group(h) for h in headers])
    print(f'lines read: {total}; lines kept (format matched): {len(rows)}; dropped: {total - len(rows)}')
    return pd.DataFrame(rows, columns=headers)


def fixed_size_window(df, window_size, step_size):
    # same as LogLLM helper.fixedSize_window on df[['Content', 'Label']]
    out = [[df['Content'].iloc[i:i + window_size].values,
            max(df['Label'].iloc[i:i + window_size]),
            df['Label'].iloc[i:i + window_size].values.tolist()]
           for i in range(0, len(df), step_size)]
    return pd.DataFrame(out, columns=['Content', 'Label', 'item_Label'])


def finish(sess):
    sess = sess[['Content', 'Label', 'item_Label']].copy()
    sess['session_length'] = sess['Content'].apply(len)
    sess['Content'] = sess['Content'].apply(lambda x: SPLITTER.join(x))
    return sess


def info(sess):
    a = int(sess['Label'].sum())
    return (f"max session length: {sess['session_length'].max()}; mean session length: {sess['session_length'].mean()}\n"
            f"number of anomalous sessions: {a}; number of normal sessions: {len(sess) - a}; "
            f"number of total sessions: {len(sess)}\n")


def main():
    in_dir, out_dir = sys.argv[1], sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    headers, regex = generate_logformat_regex(LOG_FORMAT)
    df = log_to_dataframe(os.path.join(in_dir, 'BGL.log'), regex, headers)
    structured = os.path.join(out_dir, 'BGL.log_structured.csv')
    df.to_csv(structured, index=False, escapechar='\\')
    df = pd.read_csv(structured)
    print('structured rows read back:', len(df))

    df['Label'] = df['Label'].apply(lambda x: int(x != '-'))
    train_len = int(TRAIN_RATIO * len(df))
    df_train = df[:train_len]
    df_test = df[train_len:].reset_index(drop=True)

    train = finish(fixed_size_window(df_train[['Content', 'Label']], WINDOW, STEP))
    test = finish(fixed_size_window(df_test[['Content', 'Label']], WINDOW, STEP))
    train.to_csv(os.path.join(out_dir, 'train.csv'), index=False)
    test.to_csv(os.path.join(out_dir, 'test.csv'), index=False)
    for name, s in (('train', train), ('test', test)):
        with open(os.path.join(out_dir, f'{name}_info.txt'), 'w') as f:
            f.write(info(s))
        print(f'{name}:\n{info(s)}')
    print(f'paper Table I: train 37,708 windows / 4,009 anomalous; test 9,427 / 817')
    print(f'time: {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
