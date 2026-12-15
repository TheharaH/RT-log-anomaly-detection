# BGL versions of the PLELog notebook helpers (plelog-04, and later plelog-05).
# plelog_helpers.py is used unchanged; this file imports everything from it and adds or replaces
# only the functions that are HDFS-specific there. Our own code, not the authors'.
#
# In the notebook:  from plelog_bgl_helpers import *
# New here:      get_bgl_data, load_bgl_logllm_split (plelog-05)
# BGL versions:  link_data, run_plelog, run_summary, save_outputs, results_vs_paper
# Everything else (setup, install_packages, show_environment, get_zenodo_data, clone_authors_code,
# copy_changed_files, run_live, stamp, tidy, ...) comes from plelog_helpers.py as it is.
import json

import plelog_helpers as H
from plelog_helpers import *  # noqa: F401,F403
from plelog_helpers import Markdown, glob, hashlib, metrics, os, pd, re, run_live, shutil, show_table, show_text, size_str, stamp, \
    time, tidy, urllib

LOGHUB_BGL_URL = 'https://zenodo.org/records/8196385/files/BGL.zip?download=1'
PAPER_BGL = dict(P=0.965, R=0.999, F1=0.982)  # paper Table I, BGL (the paper gives no label F1 for BGL)


def get_bgl_data():
    # LogHub BGL.log (Zenodo record 8196385), the BGL data the paper used; returns its folder
    z = f'{H.TMP}/loghub-bgl'
    os.makedirs(z, exist_ok=True)
    zip_path = f'{z}/BGL.zip'
    if not os.path.exists(f'{z}/BGL.log'):
        stamp('downloading BGL.zip from LogHub on Zenodo')
        last = [0]

        def progress(n, block, total):
            if time.time() - last[0] > 30:
                stamp(f'downloaded {n * block / 1e6:.0f} of {total / 1e6:.0f} MB')
                last[0] = time.time()
        urllib.request.urlretrieve(LOGHUB_BGL_URL, zip_path, progress)
        stamp('download finished, extracting')
        H.sh(f'unzip -o -q {zip_path} -d {z}')
        stamp('extracted: ' + ', '.join(sorted(os.listdir(z))))
    log = f'{z}/BGL.log'
    md5 = hashlib.md5()
    lines = anomalous = 0
    nodes = set()
    with open(log, 'rb') as f:
        for line in f:
            md5.update(line)
            lines += 1
            anomalous += not line.startswith(b'-')
            nodes.add(line.split()[3])
    data = pd.DataFrame({'value': {
        'BGL.log lines': f'{lines:,}',
        'Anomalous lines (label not "-")': f'{anomalous:,}',
        'Nodes': f'{len(nodes):,}',
        'BGL.log md5': md5.hexdigest(),
    }})
    assert (lines, anomalous) == (4747963, 348460), 'BGL.log differs from the paper (4,747,963 lines, 348,460 anomalous)'
    show_table(data, 'BGL checks (paper: 4,747,963 messages, 348,460 anomalous)')
    H.SHOW.append(Markdown('First BGL.log line: `' + open(log, encoding='utf-8').readline().strip() + '`'))
    tidy()
    return z


def link_data(pkg, ra, bgl):
    # link BGL.log (LogHub) and the GloVe vectors (Zenodo package) into the folders the code expects
    for src, dst in [(f'{bgl}/BGL.log', 'datasets/BGL/BGL.log'),
                     (f'{pkg}/datasets/glove.6B.300d.txt', 'datasets/glove.6B.300d.txt')]:
        os.makedirs(os.path.dirname(f'{ra}/{dst}'), exist_ok=True)
        if not os.path.exists(f'{ra}/{dst}'):
            os.symlink(src, f'{ra}/{dst}')
        stamp(f'linked {dst}')


# LogLLM's BGL log line format (LogLLM prepareData/sliding_window.py and helper.py)
LOGLLM_BGL_FORMAT = '<Label> <Id> <Date> <Code1> <Time> <Code2> <Component1> <Component2> <Level> <Content>'


def load_bgl_logllm_split(bgl, ra):
    # LogLLM's BGL windows (train.csv, test.csv from the notebook input) turned into PLELog sequences.
    # The csv files hold each window's text, not line numbers, so the windows are rebuilt from BGL.log the way
    # LogLLM builds them (lines matching its log format, first 80% train, windows of 100 lines, step 100) and every
    # window is checked against the csv files (text, line labels, window label, length).
    # Writes datasets/BGL/raw_log_seqs.txt and label.txt, which the authors' BGL loader reads instead of making its
    # own per-node windows, and the window ids for CommonSplit.py (validation = 10% of train, seed 42).
    found = sorted(glob.glob('/kaggle/input/**/test.csv', recursive=True))
    assert found, "add the dataset with LogLLM's BGL train.csv and test.csv as an input"
    src = os.path.dirname(found[0])
    stamp(f'split files found in {src}: {sorted(os.listdir(src))}')
    headers, regex = [], ''
    parts = re.split(r'(<[^<>]+>)', LOGLLM_BGL_FORMAT)
    for k, p in enumerate(parts):
        if k % 2 == 0:
            regex += re.sub(' +', '\\\\s+', p)
        else:
            h = p.strip('<>')
            regex += f'(?P<{h}>.*?)'
            headers.append(h)
    rx = re.compile('^' + regex + '$')
    kept = []  # (line number in BGL.log, line label, message text) for lines that match LogLLM's format
    with open(f'{bgl}/BGL.log', encoding='latin-1') as f:
        for idx, line in enumerate(f):
            m = rx.search(line.strip())
            if m:
                kept.append((idx, int(m.group('Label') != '-'), m.group('Content')))
    n_train = int(0.8 * len(kept))
    stamp(f'BGL.log lines in LogLLM format {len(kept):,}, first 80% = {n_train:,} lines for train')
    seq_file, label_file = f'{ra}/datasets/BGL/raw_log_seqs.txt', f'{ra}/datasets/BGL/label.txt'
    split = f'{H.TMP}/logllm-bgl-split'
    os.makedirs(split, exist_ok=True)
    expected = {'train': (37708, 4009), 'test': (9427, 817)}
    rows, checks = {}, {}
    with open(seq_file, 'w') as seqs, open(label_file, 'w') as labels:
        for name, part in [('train', kept[:n_train]), ('test', kept[n_train:])]:
            d = pd.read_csv(f'{src}/{name}.csv')
            stamp(f'read {name}.csv {len(d):,} windows')
            windows = [part[i:i + 100] for i in range(0, len(part), 100)]
            assert len(windows) == len(d), f'{name}: {len(windows)} rebuilt windows, {len(d)} in {name}.csv'
            bad_text = bad_label = 0
            for i, (w, row) in enumerate(zip(windows, d.itertuples())):
                # the csv cuts a message at a NUL byte (3 BGL lines have one), so compare up to it
                if ' ;-; '.join(c.split('\x00')[0] for _, _, c in w) != row.Content:
                    bad_text += 1
                line_labels = [l for _, l, _ in w]
                if line_labels != json.loads(row.item_Label) or row.Label != max(line_labels) or row.session_length != len(w):
                    bad_label += 1
                seqs.write(f'{name}_{i}:' + ' '.join(str(idx) for idx, _, _ in w) + '\n')
                labels.write(f'{name}_{i}:' + ('Anomalous' if row.Label else 'Normal') + '\n')
            pd.DataFrame({'BlockId': [f'{name}_{i}' for i in range(len(d))], 'Label': d.Label}).to_csv(
                f'{split}/{name}.csv', index=False)
            rows[name + '.csv'] = {'Windows': len(d), 'Normal': int((d.Label == 0).sum()), 'Anomalous': int(d.Label.sum()),
                                   'Expected (LogLLM)': f'{expected[name][0]:,} / {expected[name][1]:,}'}
            assert (len(d), int(d.Label.sum())) == expected[name], f'{name}: counts differ from LogLLM'
            checks[f'{name}: windows whose text differs from BGL.log'] = bad_text
            checks[f'{name}: windows whose labels or length differ'] = bad_label
    assert all(v == 0 for v in checks.values()), checks
    os.environ['COMMON_SPLIT_DIR'] = split  # read by CommonSplit.py
    valid = pd.read_csv(f'{split}/train.csv').sample(frac=0.1, random_state=42)  # same slice CommonSplit.py uses
    rows['  of which validation'] = {'Windows': len(valid), 'Normal': int((valid.Label == 0).sum()),
                                     'Anomalous': int(valid.Label.sum()), 'Expected (LogLLM)': ''}
    show_table(pd.DataFrame(rows).T.style.format('{:,}', subset=['Windows', 'Normal', 'Anomalous']),
               "LogLLM's BGL split (first 80% of lines train, windows of 100 lines)")
    show_table(pd.DataFrame({'count': checks}), 'Checks against BGL.log (all must be 0)')
    tidy()


def run_plelog(cmd, logname, paper=True):
    # runs the authors' script; our PLELog.py writes test-predictions-1.csv (last epoch) and -2.csv (best)
    os.environ['PLELOG_DUMP'] = f'{H.OUT}/test-predictions'
    for f in glob.glob(f'{H.OUT}/test-predictions-*.csv'):
        os.remove(f)
    run_live(cmd, H.RA, logname)
    try:
        run_summary(logname, paper)
    except Exception as e:  # a summary problem must never stop the saving cells
        stamp(f'summary skipped: {e}')


def run_summary(logname, paper=True):
    # short plain-text summary of a PLELog run, picked from the lines the authors' code printed
    log = open(f'{H.OUT}/{logname}').read()
    lines = [l for l in log.splitlines() if re.match(r'\d{4}-\d\d-\d\d \d\d:\d\d:\d\d', l)]
    ts = lambda l: pd.Timestamp(l[:19])
    find = lambda pat: next((l for l in lines if re.search(pat, l)), None)

    def mins(a, b):
        la, lb = find(a), find(b)
        if not (la and lb):
            return ''
        m = (ts(lb) - ts(la)).total_seconds() / 60
        return f' ({m / 60:.0f} h {m % 60:.0f} min)' if m >= 60 else f' ({m:.0f} min)'
    num = lambda pat, t=log: re.search(pat, t)
    out = []
    first = 'Start loading BGL log sequences' if find('Start loading BGL log sequences') else 'Start load from previous extraction'
    if find(first):
        out.append('Parse BGL.log' + mins(first, 'All data preparation finished'))
        m = num(r'Get total (\d+) templates')
        tf = glob.glob(f'{H.RA}/datasets/BGL/persistences/*/NC_templates.txt')
        if m:
            out.append(f'  Drain found {m.group(1)} log templates, e.g.')
        if tf:
            for t in open(tf[0]).read().splitlines()[:3]:
                n, text = re.search(r'size=(\d+)\s*:\s*(.*)', t).groups()
                out.append(f'    {text[:60]:<60} {int(n):>10,} lines')
    sp = {k: num(rf'{k}: (\d+) Normal, (\d+) Anomalous') for k in ['Train', 'Dev', 'Test']}
    if all(sp.values()):
        f = lambda k: f'{int(sp[k].group(1)):>7,} normal / {int(sp[k].group(2)):>6,} anomalous'
        total = sum(int(sp[k].group(i)) for k in sp for i in (1, 2))
        out += [f'  Sequences {total:,}' + (' (paper 85,577)' if paper else ''),
                f'  Split  train {f("Train")}', f'         valid {f("Dev")}', f'         test  {f("Test")}']
    m = num(r'Get Total (\d+) clusters')
    if m:
        out += ['', 'Estimate training labels' + mins('Start training model', r'TP: \d+\. TN'),
                f'  HDBSCAN found {m.group(1)} clusters']
        m = num(r'TP: (\d+)\. TN: \d+, FP: (\d+)\. FN: (\d+)')
        f1 = num(r'Training set precision: [\d.]+, recallL: [\d.]+, F1: (\d+\.\d+)')
        if m and f1:
            out.append(f'  Labels vs truth  TP {int(m.group(1)):,}  FP {int(m.group(2)):,}  FN {int(m.group(3)):,}'
                       f'  F1 {float(f1.group(1)):.3f}')
    epochs, losses, lr, last_f1, best_f1, start = [], [], None, None, 0, None
    for l in lines:
        if '=== Final Model ===' in l:
            break
        m = re.search(r'Starting epoch: \d+ .*learning rate: \[([\d.e-]+)\]', l)
        if m:
            lr, losses, start = float(m.group(1)), [], ts(l)
        m = re.search(r'loss:([\d.]+)', l)
        if m:
            losses.append(float(m.group(1)))
        m = re.search(r'F1 score = ([\d.]+)', l)
        if m:
            last_f1 = float(m.group(1)) / 100
            best_f1 = max(best_f1, last_f1)
        if re.search(r'Training epoch \d+ finished', l):
            epochs.append((start, ts(l), lr, sum(losses) / max(len(losses), 1), last_f1, best_f1))
    if epochs:
        L, Hs = num(r'Num Layers: (\d+)'), num(r'Hidden Size: (\d+)')
        out += ['', f'Train GRU: {L.group(1) if L else "?"} layer, hidden {Hs.group(1) if Hs else "?"}, {len(epochs)} epochs'
                + mins('Starting epoch: 1 ', '=== Final Model ===')]
        for i, (a, b, lr, loss, f1, best) in enumerate(epochs, 1):
            out.append(f'  Epoch {i:>2}/{len(epochs)}  {(b - a).total_seconds() / 60:.1f} min  lr {lr:.1e}'
                       f'  loss {loss:.3f}  val F1 {f1:.3f}  best {best:.3f}')
    tail = log.split('=== Final Model ===', 1)[-1] if '=== Final Model ===' in log else ''
    tests = re.findall(r'TP: (\d+), TN: (\d+), FN: (\d+), FP: (\d+)', tail)
    if tests:
        out += ['', 'Test' + mins('=== Final Model ===', 'All Finished')]
        for name, (TP, TN, FN, FP) in zip(['last-epoch model', 'best model      '], tests):
            out.append(f'  {name}  TP {int(TP):,}  FP {int(FP):,}  FN {int(FN):,}')
    show_text(out)
    H.SHOW.append(Markdown(f'Full log: `{logname}` in the output folder'))
    tidy()


TRAINED = [  # (folder in the authors' code, name in the output folder, what it is for)
    ('outputs/models/PLELog/BGL_IBM/model', 'models', 'trained GRU models (best on validation and last epoch)'),
    ('datasets/BGL/persistences', 'parser-and-template-vectors', 'trained Drain parser and template vectors, needed to reuse the model'),
    ('outputs/results/PLELog/BGL_IBM/prob_label_res', 'estimated-train-labels', 'labels HDBSCAN estimated for the training sequences'),
    ('datasets/BGL/inputs/IBM', 'split-train-dev-test', 'sequence ids of the train, validation and test sets'),
]
FILES = [
    ('test-predictions-1.csv', 'one prediction per test sequence, last-epoch model'),
    ('test-predictions-2.csv', 'one prediction per test sequence, best model'),
    ('code-changes.diff', 'our changes to the authors\' code'),
]


def save_outputs(logname, folders=TRAINED):
    # copy what the run produced into the output folder and list it
    rows = {}
    for src, name, why in folders:
        if os.path.exists(f'{H.RA}/{src}'):
            shutil.copytree(f'{H.RA}/{src}', f'{H.OUT}/{name}', dirs_exist_ok=True)
            files = [p for p in glob.glob(f'{H.OUT}/{name}/**/*', recursive=True) if os.path.isfile(p)]
            rows[name + '/'] = dict(files=len(files), size=size_str(sum(map(os.path.getsize, files))), purpose=why)
        else:
            stamp(f'not found, not saved: {src}')
    for name, why in FILES + [(logname, 'full log of the run')]:
        if os.path.exists(f'{H.OUT}/{name}'):
            rows[name] = dict(files=1, size=size_str(os.path.getsize(f'{H.OUT}/{name}')), purpose=why)
    show_table(pd.DataFrame(rows).T.rename_axis(None), f'Saved in {H.OUT}')
    tidy()


def results_vs_paper(logname, label, paper=True):
    # precision, recall and F1 from the per-sequence predictions; paper=True adds the paper's row (Table I, BGL)
    rows = [dict(run='Paper, Table I (BGL)', **PAPER_BGL)] if paper else []
    for tag, n in [('last-epoch model', 1), ('best-on-validation model', 2)]:
        f = f'{H.OUT}/test-predictions-{n}.csv'
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, header=None, names=['sequence', 'label', 'pred', 'p_anomalous'])
        TP = int(((d.label == 'Anomalous') & (d.pred == 'Anomalous')).sum())
        FP = int(((d.label == 'Normal') & (d.pred == 'Anomalous')).sum())
        FN = int(((d.label == 'Anomalous') & (d.pred == 'Normal')).sum())
        TN = int(((d.label == 'Normal') & (d.pred == 'Normal')).sum())
        P, R, F1 = metrics(TP, FP, FN)
        rows.append(dict(run=f'{label}, {tag}', test_sequences=len(d), TP=TP, FP=FP, FN=FN, TN=TN, P=P, R=R, F1=F1))
    res = pd.DataFrame(rows).set_index('run')
    res.to_csv(f'{H.OUT}/results-vs-paper.csv' if paper else f'{H.OUT}/results.csv')
    show = res.rename(columns={'test_sequences': 'Test sequences'}).rename_axis(None)
    counts = ['Test sequences', 'TP', 'FP', 'FN', 'TN']
    show[counts] = show[counts].astype('Int64')
    show_table(show.style.format('{:.3f}', subset=['P', 'R', 'F1'])
               .format('{:,}', subset=counts, na_rep='')
               .highlight_max(subset=['F1'], color='#d4edda'), 'Test results against the paper' if paper else 'Test results')

    # cross-check against the counts the code printed itself
    log = open(f'{H.OUT}/{logname}').read()
    tail = log.split('=== Final Model ===', 1)[-1] if '=== Final Model ===' in log else ''
    printed = re.findall(r'TP: (\d+), TN: (\d+), FN: (\d+), FP: (\d+)', tail)
    chk = []
    for (tag, n), c in zip([('last-epoch model', 1), ('best-on-validation model', 2)], printed):
        TP, TN, FN, FP = map(int, c)
        r = res.loc[f'{label}, {tag}']
        chk.append(dict(model=tag, TP=TP, FP=FP, FN=FN, TN=TN, matches_table=(TP, FP, FN, TN) == (r.TP, r.FP, r.FN, r.TN)))
    if chk:
        show_table(pd.DataFrame(chk).set_index('model').rename_axis(None).rename(columns={'matches_table': 'Matches table'})
                   .style.format('{:,}', subset=['TP', 'FP', 'FN', 'TN']), 'Counts printed by the authors\' code (cross-check)')

    # quality of the estimated training labels (the paper reports this only for HDFS)
    m = re.search(r'^TP (\d+) TN (\d+) FP (\d+) FN (\d+)', log, re.M)
    if m:
        TP, TN, FP, FN = map(int, m.groups())
        P, R, F1 = metrics(TP, FP, FN)
        lab = pd.DataFrame([{'Sequences': TP + TN + FP + FN, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                             'Accuracy': (TP + TN) / (TP + TN + FP + FN), 'P': P, 'R': R, 'F1': F1}],
                           index=['Estimated training labels'])
        show_table(lab.style.format('{:,}', subset=['Sequences', 'TP', 'FP', 'FN', 'TN'])
                   .format('{:.3f}', subset=['Accuracy', 'P', 'R', 'F1']), 'Estimated training labels')
    stamp(f'notebook finished, total {(time.time() - H.T0) / 60:.1f} min')
    H.SHOW.append(Markdown(f'Notebook finished in {(time.time() - H.T0) / 60:.0f} min.'))
    tidy()
    return res


def results(logname, label):
    # the same tables without the paper's numbers
    return results_vs_paper(logname, label, paper=False)
