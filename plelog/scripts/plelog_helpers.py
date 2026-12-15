# Helper functions shared by the PLELog notebooks (plelog-01, plelog-02, plelog-03).
# Our own code, not the authors'. It is imported by the notebooks and is not copied into the authors' folders.
#
# Logging: every step prints a timestamped line live (the Kaggle log keeps them all);
# at the end of a cell, tidy() replaces the progress lines with clean tables.
import glob
import hashlib
import importlib.metadata as md
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import urllib.request

import pandas as pd
from IPython.display import Markdown, clear_output, display

pd.set_option('display.max_colwidth', None)

ZENODO_URL = 'https://zenodo.org/api/records/5910349/files/PLELog.7z/content'
AUTHORS_REPO = 'https://github.com/YangLin-George/PLELog.git'
SCRIPTS = os.path.dirname(os.path.abspath(__file__))

# our changed files -> their folder in the authors' code
CHANGED = {
    'PLELog.py': 'approaches/',
    'CommonSplit.py': 'preprocessing/datacutter/',
    'clustering.py': 'models/',
    'AutoLabeling.py': 'preprocessing/',
    'BasicLoader.py': 'preprocessing/',
    'statistics.py': 'representations/templates/',
}

# set by setup() and the code functions
T0 = time.time()
OUT = TMP = RA = None
SHOW = []  # clean outputs of the current cell


# logging and display

def stamp(msg):
    # progress line: shown live while the cell runs and kept in the Kaggle log
    print(f"[{time.strftime('%H:%M:%S')} | +{(time.time() - T0) / 60:.1f} min] {msg}", flush=True)


def tidy():
    # end of cell: remove the progress lines from the cell and show only the clean outputs
    clear_output()
    for item in SHOW:
        display(item)
    SHOW.clear()


def sh(cmd, cwd=None, show=False):
    # run a shell command; its output is printed (kept in the Kaggle log, cleared from the cell by tidy())
    r = subprocess.run(cmd, shell=True, cwd=cwd, text=True, capture_output=True)
    out = (r.stdout + r.stderr).rstrip()
    if out and (show or r.returncode != 0 or len(out) < 20000):
        print(out, flush=True)
    if r.returncode != 0:
        raise RuntimeError(f'command failed (exit code {r.returncode}): {cmd}')
    return r.stdout


def show_table(df, title):
    # shown at once and again after tidy()
    for item in (Markdown(f'**{title}**'), df):
        display(item)
        SHOW.append(item)


def show_text(lines):
    SHOW.append(Markdown('```text\n' + '\n'.join(lines) + '\n```'))


def size_str(n):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if n < 1000 or unit == 'GB':
            return f'{n:.0f} {unit}' if unit in ('B', 'KB') else f'{n:.1f} {unit}'
        n /= 1000


def file_table(paths, root, folders=()):
    # one row per file; files inside the given folders are summed into one row per folder
    rows = {}
    for p in sorted(paths):
        rel = os.path.relpath(p, root)
        key = next((f + '/' for f in folders if rel.startswith(f + '/')), rel)
        n, b = rows.get(key, (0, 0))
        rows[key] = (n + 1, b + os.path.getsize(p))
    return pd.DataFrame({'files': {k: v[0] for k, v in rows.items()},
                         'size': {k: size_str(v[1]) for k, v in rows.items()}}).rename_axis(None)


# setup

def setup(name, rows=None):
    # output and working folders, and which version of these scripts is used
    global T0, OUT, TMP
    T0 = time.time()
    OUT = f'/kaggle/working/{name}'   # kept by Kaggle as outputs
    TMP = '/tmp/plelog'                # large working files, not kept
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(TMP, exist_ok=True)
    os.environ['PYTHONUNBUFFERED'] = '1'
    r = subprocess.run('git log -1 --format="%h, %ad" --date=short', shell=True, cwd=SCRIPTS, text=True, capture_output=True)
    b = subprocess.run('git rev-parse --abbrev-ref HEAD', shell=True, cwd=SCRIPTS, text=True, capture_output=True)
    version = f'branch {b.stdout.strip()}, commit {r.stdout.strip()}' if r.returncode == 0 else 'not a git checkout'
    stamp(f'scripts: {version}')
    info = {'Output folder': OUT, 'Working folder': TMP, 'Scripts used': version}
    info.update(rows or {})
    show_table(pd.DataFrame({'value': info}), 'Setup')
    tidy()
    return OUT, TMP


# environment

def install_packages():
    stamp('installing drain3 0.9.9, hdbscan, py7zr')
    sh(f'{sys.executable} -m pip install -q drain3==0.9.9 hdbscan py7zr')
    stamp('installed')
    # Drain3 0.9.9 imports KeysView from collections, which moved to collections.abc in Python 3.10
    for f in glob.glob('/usr/local/lib/python3*/dist-packages/drain3/drain.py') + \
            glob.glob(sys.prefix + '/lib/python3*/site-packages/drain3/drain.py'):
        s = open(f).read()
        if 'from collections import KeysView' in s:
            open(f, 'w').write(s.replace('from collections import KeysView', 'from collections.abc import KeysView'))
            stamp('Drain3 import fixed')


def show_environment():
    import torch
    pkgs = ['torch', 'numpy', 'scipy', 'scikit-learn', 'hdbscan', 'drain3', 'pandas', 'joblib']
    versions = pd.DataFrame({'version': [md.version(p) for p in pkgs]}, index=pkgs)
    versions.loc['python'] = platform.python_version()
    gpu = torch.cuda.is_available()
    ram = int(open('/proc/meminfo').readline().split()[1]) / 1e6
    hw = pd.DataFrame({'value': {
        'GPU': f'{torch.cuda.device_count()} x {torch.cuda.get_device_name(0)}' if gpu else 'none',
        'GPU memory (GB)': round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if gpu else 0,
        'CUDA available to PyTorch': gpu,
        'CPU cores': os.cpu_count(),
        'RAM (GB)': round(ram, 1),
        'Free disk in output folder (GB)': round(shutil.disk_usage(OUT).free / 1e9, 1),
    }})
    show_table(versions, 'Package versions')
    show_table(hw, 'Hardware')
    tidy()


# data

def count_lines(p):
    with open(p, 'rb') as f:
        return sum(chunk.count(b'\n') for chunk in iter(lambda: f.read(1 << 24), b''))


def get_zenodo_data():
    # download the authors' Zenodo package, check it, return the folder it was unpacked to
    import py7zr
    z = f'{TMP}/zenodo'
    os.makedirs(z, exist_ok=True)
    zip_path = f'{z}/PLELog.7z'
    if not os.path.exists(zip_path):
        stamp('downloading PLELog.7z from Zenodo (519 MB)')
        last = [0]

        def progress(n, block, total):
            if time.time() - last[0] > 30:
                stamp(f'downloaded {n * block / 1e6:.0f} of {total / 1e6:.0f} MB')
                last[0] = time.time()
        urllib.request.urlretrieve(ZENODO_URL, zip_path, progress)
        stamp('download finished')
    md5 = hashlib.md5()
    with open(zip_path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 24), b''):
            md5.update(chunk)
    if not os.path.exists(f'{z}/x/PLELog'):
        stamp('extracting PLELog.7z')
        with py7zr.SevenZipFile(zip_path) as zf:
            names = [f.filename for f in zf.list() if not f.is_directory and not f.filename.endswith('.pyc')]
            zf.extract(path=f'{z}/x', targets=names)
        stamp('extracted')
    pkg = f'{z}/x/PLELog'
    labels = pd.read_csv(f'{pkg}/datasets/HDFS/label.txt', header=None, names=['block', 'label'])
    data = pd.DataFrame({'value': {
        'PLELog.7z size (MB)': round(os.path.getsize(zip_path) / 1e6, 1),
        'PLELog.7z md5': md5.hexdigest(),
        'HDFS.log lines': f'{count_lines(pkg + "/datasets/HDFS/HDFS.log"):,}',
        'Blocks in label.txt': f'{len(labels):,}',
        'Normal blocks (label 0)': f'{(labels.label == 0).sum():,}',
        'Anomalous blocks (label 1)': f'{(labels.label == 1).sum():,}',
    }})
    show_table(data, 'Data checks (expected 11,175,629 lines, 558,223 normal, 16,916 anomalous)')
    show_table(file_table([f'{pkg}/datasets/HDFS/HDFS.log', f'{pkg}/datasets/HDFS/label.txt',
                           f'{pkg}/datasets/glove.6B.300d.txt'], pkg), 'Data files used')
    SHOW.append(Markdown('First HDFS.log line: `' + open(f'{pkg}/datasets/HDFS/HDFS.log').readline().strip() + '`'))
    tidy()
    return pkg


def load_common_split(pkg):
    # LogLLM's split (train.csv, test.csv) from the notebook input; checks counts and labels
    found = sorted(glob.glob('/kaggle/input/**/test.csv', recursive=True))
    assert found, 'add the dataset ranudeefernando/logllm-hdfs-split-seed42 as an input'
    src = os.path.dirname(found[0])
    stamp(f'split files found in {src}: {sorted(os.listdir(src))}')
    pool = pd.read_csv(f'{src}/train.csv', usecols=['BlockId', 'Label'])
    test_blocks = pd.read_csv(f'{src}/test.csv', usecols=['BlockId', 'Label'])
    valid = pool.sample(frac=0.1, random_state=42)  # same slice CommonSplit.py uses for validation
    stamp(f'read train.csv {len(pool):,} rows, test.csv {len(test_blocks):,} rows')
    split = f'{TMP}/common-split'
    os.makedirs(split, exist_ok=True)
    pool.to_csv(f'{split}/train.csv', index=False)
    test_blocks.to_csv(f'{split}/test.csv', index=False)
    os.environ['COMMON_SPLIT_DIR'] = split  # read by CommonSplit.py
    # PLELog's label file must give every block the same label as LogLLM's files
    plabels = pd.read_csv(f'{pkg}/datasets/HDFS/label.txt', header=None, names=['BlockId', 'plelog']).drop_duplicates('BlockId')
    both = pd.concat([pool, test_blocks]).merge(plabels, on='BlockId', how='left')
    expected = {'Train pool': (460048, 13385), 'Test': (115013, 3453)}
    rows = {}
    for name, d in [('Train pool', pool), ('  of which validation', valid),
                    ('  of which training', pool.drop(valid.index)), ('Test', test_blocks)]:
        exp = expected.get(name)
        rows[name] = {'Blocks': len(d), 'Normal': int((d.Label == 0).sum()), 'Anomalous': int(d.Label.sum()),
                      'Expected': f'{exp[0]:,} / {exp[1]:,}' if exp else ''}
        if exp:
            assert (len(d), int(d.Label.sum())) == exp, f'{name}: counts differ from LogLLM'
    checks = {
        'Blocks in both train and test': len(set(pool.BlockId) & set(test_blocks.BlockId)),
        'Blocks missing from PLELog labels': int(both.plelog.isna().sum()),
        'Blocks where PLELog and LogLLM labels differ': int((both.plelog != both.Label).sum()),
    }
    assert all(v == 0 for v in checks.values()), checks
    show_table(pd.DataFrame(rows).T.style.format('{:,}', subset=['Blocks', 'Normal', 'Anomalous']),
               "LogLLM's split (random 80/20, seed 42)")
    show_table(pd.DataFrame({'count': checks}), 'Checks (all must be 0)')
    tidy()


# authors' code

def clone_authors_code(commit):
    # the authors' repository at a fixed commit
    global RA
    RA = f'{TMP}/run/PLELog'  # the code finds its root by the folder name PLELog
    if not os.path.exists(RA):
        stamp('cloning github.com/YangLin-George/PLELog')
        sh(f'git clone -q {AUTHORS_REPO} {RA}')
        sh(f'git checkout -q {commit}', cwd=RA)
    stamp('code at commit ' + sh('git log -1 --format="%h, %ad, %s" --date=short', cwd=RA).strip())
    return RA


def copy_package_code(pkg):
    # the code copy inside the Zenodo package (used with the released model)
    global RA
    RA = f'{TMP}/run/PLELog'
    if not os.path.exists(RA):
        shutil.copytree(pkg, RA)
        # a local git record of the code files only, so code-changes.diff can list our changes
        sh("git init -q && git add '*.py' && git -c user.name=x -c user.email=x commit -qm package", cwd=RA)
        shutil.copytree(f'{pkg}/logs', f'{OUT}/authors-2022-logs', dirs_exist_ok=True)
        stamp('authors\' 2022 logs saved to authors-2022-logs/')
    stamp('code from the Zenodo package')
    return RA


def copy_changed_files(ra):
    # our changed files (scripts folder) replace the authors' files; CommonSplit.py is new
    rows = {}
    for f, dest in CHANGED.items():
        target = f'{ra}/{dest}{f}'
        rows[f] = {'goes to': dest + f, 'replaces': 'authors\' file' if os.path.exists(target) else 'new file'}
        shutil.copy(f'{SCRIPTS}/{f}', target)
        stamp(f'{f} -> {dest}{f}')
    sh('git add ' + ' '.join(d + f for f, d in CHANGED.items()), cwd=ra)
    with open(f'{OUT}/code-changes.diff', 'w') as out:
        out.write(sh('git diff --cached --ignore-cr-at-eol', cwd=ra))  # full diff kept in the outputs
    stat = sh('git diff --cached --ignore-cr-at-eol --shortstat', cwd=ra).strip()
    show_table(pd.DataFrame(rows).T, 'Our changed files')
    SHOW.append(Markdown(f'Changes: {stat}. Full diff: `code-changes.diff` in the output folder.'))
    tidy()


def link_data(pkg, ra):
    # link the authors' data into the folders the code expects
    os.makedirs(f'{ra}/datasets/HDFS', exist_ok=True)
    for p in ['datasets/HDFS/HDFS.log', 'datasets/HDFS/label.txt', 'datasets/glove.6B.300d.txt']:
        if not os.path.exists(f'{ra}/{p}'):
            os.symlink(f'{pkg}/{p}', f'{ra}/{p}')
    stamp('data linked')


# running the authors' script

def run_live(cmd, cwd, logname):
    # stream every line the script prints, live; progress bars are shown every 30 s
    stamp(f'running: {cmd}')
    t, last_bar, buf = time.time(), 0, ''
    with open(f'{OUT}/{logname}', 'w') as out:
        p = subprocess.Popen(cmd, shell=True, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        while True:
            ch = p.stdout.read(1)
            if not ch:
                break
            if ch not in '\r\n':
                buf += ch
                continue
            line, buf = buf, ''
            if not line.strip():
                continue
            out.write(line + '\n')
            out.flush()
            if 'it/s]' in line or 's/it]' in line:
                if time.time() - last_bar > 30:
                    stamp('progress ' + line.strip()[-140:])
                    last_bar = time.time()
            else:
                stamp(line.rstrip())
        p.wait()
    stamp(f'{logname} finished, exit code {p.returncode}, {(time.time() - t) / 60:.1f} min')
    assert p.returncode == 0, 'PLELog script failed, see the lines above'


def run_plelog(cmd, logname, paper=True):
    # runs the authors' script; our PLELog.py writes test-predictions-1.csv (last epoch) and -2.csv (best)
    os.environ['PLELOG_DUMP'] = f'{OUT}/test-predictions'
    for f in glob.glob(f'{OUT}/test-predictions-*.csv'):
        os.remove(f)
    run_live(cmd, RA, logname)
    try:
        run_summary(logname, paper)
    except Exception as e:  # a summary problem must never stop the saving cells
        stamp(f'summary skipped: {e}')


def run_summary(logname, paper=True):
    # short plain-text summary of a PLELog run, picked from the lines the authors' code printed
    log = open(f'{OUT}/{logname}').read()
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
    if find('Start extract log sequences'):
        out.append('Parse HDFS.log' + mins('Start extract log sequences', 'All data preparation finished'))
        m = num(r'Get total (\d+) templates')
        tf = glob.glob(f'{RA}/datasets/HDFS/persistences/*/NC_templates.txt')
        if m:
            out.append(f'  Drain found {m.group(1)} log templates, e.g.')
        if tf:
            for t in open(tf[0]).read().splitlines()[:3]:
                n, text = re.search(r'size=(\d+)\s*:\s*(.*)', t).groups()
                out.append(f'    {text[:60]:<60} {int(n):>10,} lines')
    sp = {k: num(rf'{k}: (\d+) Normal, (\d+) Anomalous') for k in ['Train', 'Dev', 'Test']}
    if all(sp.values()):
        f = lambda k: f'{int(sp[k].group(1)):>7,} normal / {int(sp[k].group(2)):>6,} anomalous'
        out += [f'  Split  train {f("Train")}', f'         valid {f("Dev")}', f'         test  {f("Test")}']
    m = num(r'Get Total (\d+) clusters')
    if m:
        out += ['', 'Estimate training labels' + mins('Start training model', r'TP: \d+\. TN'),
                f'  HDBSCAN found {m.group(1)} clusters']
        m = num(r'TP: (\d+)\. TN: \d+, FP: (\d+)\. FN: (\d+)')
        f1 = num(r'Training set precision: [\d.]+, recallL: [\d.]+, F1: (\d+\.\d+)')
        if m and f1:
            out.append(f'  Labels vs truth  TP {int(m.group(1)):,}  FP {int(m.group(2)):,}  FN {int(m.group(3)):,}'
                       f'  F1 {float(f1.group(1)):.3f}' + (' (paper 0.808)' if paper else ''))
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
        L, H = num(r'Num Layers: (\d+)'), num(r'Hidden Size: (\d+)')
        out += ['', f'Train GRU: {L.group(1) if L else "?"} layer, hidden {H.group(1) if H else "?"}, {len(epochs)} epochs'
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
    SHOW.append(Markdown(f'Full log: `{logname}` in the output folder'))
    tidy()


# outputs

TRAINED = [  # (folder in the authors' code, name in the output folder, what it is for)
    ('outputs/models/PLELog/HDFS_IBM/model', 'models', 'trained GRU models (best on validation and last epoch)'),
    ('datasets/HDFS/persistences', 'parser-and-template-vectors', 'trained Drain parser and template vectors, needed to reuse the model'),
    ('outputs/results/PLELog/HDFS_IBM/prob_label_res', 'estimated-train-labels', 'labels HDBSCAN estimated for the training blocks'),
    ('datasets/HDFS/inputs/IBM', 'split-train-dev-test', 'block ids of the train, validation and test sets'),
]
FILES = [
    ('test-predictions-1.csv', 'one prediction per test block, last-epoch model'),
    ('test-predictions-2.csv', 'one prediction per test block, best model'),
    ('code-changes.diff', 'our changes to the authors\' code'),
]



def save_outputs(logname, folders=TRAINED):
    # copy what the run produced into the output folder and list it
    rows = {}
    for src, name, why in folders:
        if os.path.exists(f'{RA}/{src}'):
            shutil.copytree(f'{RA}/{src}', f'{OUT}/{name}', dirs_exist_ok=True)
            files = [p for p in glob.glob(f'{OUT}/{name}/**/*', recursive=True) if os.path.isfile(p)]
            rows[name + '/'] = dict(files=len(files), size=size_str(sum(map(os.path.getsize, files))), purpose=why)
        else:
            stamp(f'not found, not saved: {src}')
    if os.path.exists(f'{OUT}/authors-2022-logs'):  # plelog-02 only
        files = glob.glob(f'{OUT}/authors-2022-logs/*')
        rows['authors-2022-logs/'] = dict(files=len(files), size=size_str(sum(map(os.path.getsize, files))),
                                          purpose='the authors\' own logs from January 2022 (Zenodo package)')
    for name, why in FILES + [(logname, 'full log of the run')]:
        if os.path.exists(f'{OUT}/{name}'):
            rows[name] = dict(files=1, size=size_str(os.path.getsize(f'{OUT}/{name}')), purpose=why)
    show_table(pd.DataFrame(rows).T.rename_axis(None), f'Saved in {OUT}')
    tidy()


def metrics(TP, FP, FN):
    P = TP / max(TP + FP, 1)
    R = TP / max(TP + FN, 1)
    return round(P, 3), round(R, 3), round(2 * P * R / max(P + R, 1e-9), 3)


def results_vs_paper(logname, label, extra_rows=(), paper=True):
    # precision, recall and F1 from the per-block predictions; paper=True adds the paper's row (Table I, HDFS)
    rows = ([dict(run='Paper, Table I', P=0.950, R=0.963, F1=0.957)] if paper else []) + list(extra_rows)
    for tag, n in [('last-epoch model', 1), ('best-on-validation model', 2)]:
        f = f'{OUT}/test-predictions-{n}.csv'
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f, header=None, names=['block', 'label', 'pred', 'p_anomalous'])
        TP = int(((d.label == 'Anomalous') & (d.pred == 'Anomalous')).sum())
        FP = int(((d.label == 'Normal') & (d.pred == 'Anomalous')).sum())
        FN = int(((d.label == 'Anomalous') & (d.pred == 'Normal')).sum())
        TN = int(((d.label == 'Normal') & (d.pred == 'Normal')).sum())
        P, R, F1 = metrics(TP, FP, FN)
        rows.append(dict(run=f'{label}, {tag}', test_blocks=len(d), TP=TP, FP=FP, FN=FN, TN=TN, P=P, R=R, F1=F1))
    res = pd.DataFrame(rows).set_index('run')
    res.to_csv(f'{OUT}/results-vs-paper.csv' if paper else f'{OUT}/results.csv')
    show = res.rename(columns={'test_blocks': 'Test blocks'}).rename_axis(None)
    counts = ['Test blocks', 'TP', 'FP', 'FN', 'TN']
    show[counts] = show[counts].astype('Int64')
    show_table(show.style.format('{:.3f}', subset=['P', 'R', 'F1'])
               .format('{:,}', subset=counts, na_rep='')
               .highlight_max(subset=['F1'], color='#d4edda'), 'Test results against the paper' if paper else 'Test results')

    # cross-check against the counts the code printed itself
    log = open(f'{OUT}/{logname}').read()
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

    # quality of the estimated training labels
    m = re.search(r'^TP (\d+) TN (\d+) FP (\d+) FN (\d+)', log, re.M)
    if m:
        TP, TN, FP, FN = map(int, m.groups())
        P, R, F1 = metrics(TP, FP, FN)
        lab = pd.DataFrame([{'Blocks': TP + TN + FP + FN, 'TP': TP, 'FP': FP, 'FN': FN, 'TN': TN,
                             'Accuracy': (TP + TN) / (TP + TN + FP + FN), 'P': P, 'R': R, 'F1': F1}],
                           index=['Estimated training labels'])
        if paper:
            lab['Paper F1'] = 0.808
        show_table(lab.style.format('{:,}', subset=['Blocks', 'TP', 'FP', 'FN', 'TN'])
                   .format('{:.3f}', subset=[c for c in ['Accuracy', 'P', 'R', 'F1', 'Paper F1'] if c in lab]),
                   'Estimated training labels' + (' (paper clustering F1 0.808)' if paper else ''))
    stamp(f'notebook finished, total {(time.time() - T0) / 60:.1f} min')
    SHOW.append(Markdown(f'Notebook finished in {(time.time() - T0) / 60:.0f} min.'))
    tidy()
    return res


def results(logname, label):
    # the same tables without the paper's numbers (notebook 03: no comparison)
    return results_vs_paper(logname, label, paper=False)
