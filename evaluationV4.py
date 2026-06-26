"""
evaluationV4.py
---------------
Systematic evaluation of QPAI-LTL v4 across (E, max_depth) combinations.

Usage
-----
    python evaluationV4.py                                              # full sweep
    python evaluationV4.py Absence                                      # one category
    python evaluationV4.py Absence --file Ab0.trace                     # single file
    python evaluationV4.py Absence --file Ab0.trace --episodes 50000 --depth 6
"""

import os
import sys
import csv
import glob
import json
import time
import hashlib
import shutil
import subprocess
import datetime

sys.path.insert(0, '/Users/elaheh.hosseinkhani/Desktop/LTLM')

from qpai_ltl4 import (
    QPAIForLTL4 as QPAIForLTL,
    parse_trace_file,
    evaluate,
    formula_to_str,
    formula_size,
)

# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these
# ─────────────────────────────────────────────────────────────────────────────

EPISODE_GRID = [ 1]
DEPTH_GRID   = [ 10]
N_RESTARTS   = 3

BASE = '/Users/elaheh.hosseinkhani/Desktop/LTLM/Scarlet/All_benchmarks'

FOLDER_CONFIGS = {
    'Absence':     f'{BASE}/RQ1-benchmarks/flie_benchmarks/TracesFiles/abscence',
    'Existence':   f'{BASE}/RQ1-benchmarks/flie_benchmarks/TracesFiles/existence',
    'Universality':f'{BASE}/RQ1-benchmarks/flie_benchmarks/TracesFiles/universality',
    'VaryingForm': f'{BASE}/RQ2-benchmarks/Varying_form/TracesFiles',
    'VaryingLen': f'{BASE}/RQ2-benchmarks/Varying_len/TracesFiles',
    'VaryingSize': f'{BASE}/RQ2-benchmarks/Varying_size/TracesFiles',
    'DisjunctionOfExistence': f'{BASE}/RQ1-benchmarks/flie_benchmarks/TracesFiles/disjunctionOfExistence',
}

LTLM_DIR        = '/Users/elaheh.hosseinkhani/Desktop/LTLM'
#EVAL_CSV        = os.path.join(LTLM_DIR, 'evaluationV4_Seperately_Friday.csv')
EVAL_CSV        = ""
ARCHIVE_DIR     = os.path.join(LTLM_DIR, 'algo_archive')
SCARLET_CACHE   = os.path.join(LTLM_DIR, 'scarlet_cache.json')

ALGO_FILES = [
    os.path.join(LTLM_DIR, 'qpai_ltl4.py'),
]

CSV_FIELDS = [
    'algo_hash', 'timestamp', 'category', 'file',
    'E', 'max_depth', 'n_restarts',
    'qpai_f1', 'qpai_precision', 'qpai_recall', 'qpai_accuracy',
    'qpai_time', 'qpai_perfect', 'qpai_formula', 'qpai_formula_size',
    'scarlet_f1', 'scarlet_time', 'scarlet_status',
]

# ─────────────────────────────────────────────────────────────────────────────
# ALGORITHM VERSIONING
# ─────────────────────────────────────────────────────────────────────────────

def compute_algo_hash():
    """SHA-256 of all algorithm source files concatenated; return first 10 chars."""
    h = hashlib.sha256()
    for path in ALGO_FILES:
        if os.path.exists(path):
            with open(path, 'rb') as f:
                h.update(f.read())
    return h.hexdigest()[:10]


def archive_algo(algo_hash):
    """Copy algorithm files into algo_archive/<hash>/ if not already there."""
    dest = os.path.join(ARCHIVE_DIR, algo_hash)
    if os.path.isdir(dest):
        return dest  # already archived

    os.makedirs(dest, exist_ok=True)

    for path in ALGO_FILES:
        if os.path.exists(path):
            shutil.copy2(path, dest)

    # Try to capture git diff for extra traceability
    git_diff = ''
    try:
        result = subprocess.run(
            ['git', 'diff', 'HEAD'],
            capture_output=True, text=True,
            cwd=LTLM_DIR, timeout=10,
        )
        git_diff = result.stdout or ''
    except Exception:
        pass

    metadata = {
        'algo_hash' : algo_hash,
        'archived_at': datetime.datetime.now().isoformat(timespec='seconds'),
        'files'     : [os.path.basename(p) for p in ALGO_FILES],
        'git_diff'  : git_diff[:5000],  # cap at 5 KB
    }
    with open(os.path.join(dest, 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  [archive] New algo version → algo_archive/{algo_hash}/")
    return dest


def restore_algo(algo_hash):
    """
    Print instructions / copy files back to restore a specific algo version.
    Called by: python evaluation.py --restore <hash>
    """
    src = os.path.join(ARCHIVE_DIR, algo_hash)
    if not os.path.isdir(src):
        print(f"ERROR: archive for hash '{algo_hash}' not found in {ARCHIVE_DIR}")
        sys.exit(1)

    print(f"\nRestoring algorithm version {algo_hash} ...")
    for fname in os.listdir(src):
        if fname.endswith('.py'):
            s = os.path.join(src, fname)
            d = os.path.join(LTLM_DIR, fname)
            # Back up current version first
            bak = d + f'.bak_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}'
            if os.path.exists(d):
                shutil.copy2(d, bak)
                print(f"  backed up: {fname} → {os.path.basename(bak)}")
            shutil.copy2(s, d)
            print(f"  restored : {fname}")

    meta_path = os.path.join(src, 'metadata.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        print(f"\n  Originally archived at: {meta.get('archived_at', '?')}")
    print("\nDone. Reload any running imports.")


def list_archives():
    """Print all archived algorithm versions."""
    if not os.path.isdir(ARCHIVE_DIR):
        print("No archives yet.")
        return
    entries = sorted(os.listdir(ARCHIVE_DIR))
    if not entries:
        print("No archives yet.")
        return
    print(f"\n{'Hash':>12}  {'Archived at':>22}  Files")
    print('─' * 60)
    for h in entries:
        meta_path = os.path.join(ARCHIVE_DIR, h, 'metadata.json')
        if os.path.exists(meta_path):
            with open(meta_path) as f:
                m = json.load(f)
            print(f"  {h:>10}  {m.get('archived_at','?'):>22}  "
                  f"{', '.join(m.get('files', []))}")
        else:
            print(f"  {h:>10}  {'?':>22}")


# ─────────────────────────────────────────────────────────────────────────────
# CSV HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def load_existing_results():
    """Load evaluation.csv; return set of (algo_hash, category, file, E, max_depth) already done."""
    done = set()
    rows = []
    if not os.path.exists(EVAL_CSV):
        return done, rows
    try:
        with open(EVAL_CSV, newline='') as f:
            reader = csv.DictReader(f)
            for row in reader:
                rows.append(row)
                key = (
                    row.get('algo_hash', ''),
                    row.get('category', ''),
                    row.get('file', ''),
                    str(row.get('E', '')),
                    str(row.get('max_depth', '')),
                )
                done.add(key)
    except Exception as e:
        print(f"  WARNING: could not read {EVAL_CSV}: {e}")
    return done, rows


def append_row(row):
    """Append one result row to evaluation.csv (creates file with header if missing)."""
    file_exists = os.path.exists(EVAL_CSV)
    with open(EVAL_CSV, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS, extrasaction='ignore')
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


# ─────────────────────────────────────────────────────────────────────────────
# SCARLET CACHE LOADER
# ─────────────────────────────────────────────────────────────────────────────

def load_scarlet_cache():
    if os.path.exists(SCARLET_CACHE):
        with open(SCARLET_CACHE) as f:
            return json.load(f)
    return {}


# ─────────────────────────────────────────────────────────────────────────────
# QPAI RUNNER
# ─────────────────────────────────────────────────────────────────────────────

def run_qpai(trace_file, E, max_depth, n_restarts=3):
    pos, neg, ops, props = parse_trace_file(trace_file)
    ops = [op for op in ops if op != 'X']   # match Scarlet operator set

    agent = QPAIForLTL(
        propositions=props,
        operators=ops,
        alpha=0.3,
        gamma=0.9,
        epsilon_min=0.1,
    )

    t0 = time.time()
    formula, prec, rec, f1, acc = agent.mine_ifr(
        pos, neg,
        E=E,
        max_depth=max_depth,
        n_restarts=n_restarts,
        max_refine=3,
    )
    elapsed = round(time.time() - t0, 3)

    return {
        'formula'   : formula_to_str(formula),
        'size'      : formula_size(formula),
        'precision' : round(prec, 4),
        'recall'    : round(rec, 4),
        'f1'        : round(f1, 4),
        'accuracy'  : round(acc, 4),
        'perfect'   : prec == 1.0 and rec == 1.0,
        'time'      : elapsed,
    }


# ─────────────────────────────────────────────────────────────────────────────
# MAIN EVALUATION LOOP
# ─────────────────────────────────────────────────────────────────────────────

def run_evaluation(categories, episode_grid, depth_grid,
                   algo_hash, done_set, scarlet_cache,
                   subset=False, single_file=None):
    """Run the grid search and append results as they complete."""
    timestamp_run = datetime.datetime.now().isoformat(timespec='seconds')
    new_rows = 0

    for cat, folder_path in categories.items():
        files = sorted(glob.glob(os.path.join(folder_path, '*.trace')))
        if single_file:
            files = [f for f in files if os.path.basename(f) == single_file]
            if not files:
                print(f"  WARNING: '{single_file}' not found in {folder_path}")
                continue
        elif subset:
            files = files[:3]

        print(f"\n{'='*70}")
        print(f"  {cat}  ({len(files)} files × {len(episode_grid)} E × {len(depth_grid)} depths"
              f" = {len(files)*len(episode_grid)*len(depth_grid)} combos)")
        print(f"{'='*70}")

        for trace_file in files:
            fname = os.path.basename(trace_file)
            cache_key = os.path.abspath(trace_file)
            sc = scarlet_cache.get(cache_key, {})
            sf1    = sc.get('f1', None)
            st     = sc.get('time', None)
            sstatus= sc.get('status', 'not_cached')

            for E in episode_grid:
                for md in depth_grid:
                    combo_key = (algo_hash, cat, fname, str(E), str(md))
                    if combo_key in done_set:
                        continue

                    print(f"  {fname:<35} E={E:>6}  d={md}  ", end='', flush=True)
                    try:
                        r = run_qpai(trace_file, E=E, max_depth=md, n_restarts=N_RESTARTS)
                        mark = '✓' if r['perfect'] else f"F1={r['f1']:.3f}"
                        print(f"{mark:>12}  {r['time']:>6.1f}s")
                    except Exception as e:
                        print(f"  ERROR: {e}")
                        r = {'formula':'ERROR','size':0,'precision':0,'recall':0,
                             'f1':0,'accuracy':0,'perfect':False,'time':0}

                    row = {
                        'algo_hash'         : algo_hash,
                        'timestamp'         : timestamp_run,
                        'category'          : cat,
                        'file'              : fname,
                        'E'                 : E,
                        'max_depth'         : md,
                        'n_restarts'        : N_RESTARTS,
                        'qpai_f1'           : r['f1'],
                        'qpai_precision'    : r['precision'],
                        'qpai_recall'       : r['recall'],
                        'qpai_accuracy'     : r['accuracy'],
                        'qpai_time'         : r['time'],
                        'qpai_perfect'      : r['perfect'],
                        'qpai_formula'      : r['formula'],
                        'qpai_formula_size' : r['size'],
                        'scarlet_f1'        : sf1,
                        'scarlet_time'      : st,
                        'scarlet_status'    : sstatus,
                    }
                    append_row(row)
                    done_set.add(combo_key)
                    new_rows += 1

    return new_rows


# ─────────────────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────────────────

def print_summary(algo_hash):
    """Quick summary of evaluation.csv for the current algo_hash."""
    if not os.path.exists(EVAL_CSV):
        print("No evaluation.csv yet.")
        return

    from collections import defaultdict
    import numpy as np

    rows = []
    with open(EVAL_CSV, newline='') as f:
        for row in csv.DictReader(f):
            if row.get('algo_hash') == algo_hash:
                rows.append(row)

    if not rows:
        print(f"No rows for algo_hash={algo_hash}.")
        return

    print(f"\n  Summary for algo_hash={algo_hash}  ({len(rows)} rows)")
    print(f"\n  {'E':>8}  {'depth':>6}  {'avg_F1':>8}  {'perfect%':>9}  {'avg_t':>8}")
    print('  ' + '─'*50)

    by_E_d = defaultdict(list)
    for r in rows:
        key = (int(r['E']), int(r['max_depth']))
        by_E_d[key].append(r)

    for (E, d) in sorted(by_E_d.keys()):
        rs = by_E_d[(E, d)]
        f1s     = [float(r['qpai_f1']) for r in rs]
        perfs   = [r['qpai_perfect'].lower() in ('true','1') for r in rs]
        times   = [float(r['qpai_time']) for r in rs]
        print(f"  {E:>8}  {d:>6}  {np.mean(f1s):>8.3f}  "
              f"{100*sum(perfs)/len(perfs):>8.1f}%  {np.mean(times):>7.1f}s")


if __name__ == '__main__':
    args = sys.argv[1:]

    # ── Special commands ────────────────────────────────────────────────────
    if args and args[0] == '--restore':
        if len(args) < 2:
            print("Usage: python evaluation.py --restore <algo_hash>")
            sys.exit(1)
        restore_algo(args[1])
        sys.exit(0)

    if args and args[0] == '--list-archives':
        list_archives()
        sys.exit(0)

    if args and args[0] == '--summary':
        algo_hash = compute_algo_hash()
        print_summary(algo_hash)
        sys.exit(0)

    # ── Normal evaluation run ───────────────────────────────────────────────
    subset = '--subset' in args
    args   = [a for a in args if a != '--subset']

    # Optional: --file <filename> restricts to a single trace file
    single_file = None
    if '--file' in args:
        idx = args.index('--file')
        if idx + 1 >= len(args):
            print("Usage: python evaluation.py <Category> --file <filename.trace>")
            sys.exit(1)
        single_file = args[idx + 1]
        args = args[:idx] + args[idx + 2:]

    # Optional: --episodes <E> restricts episode grid to a single value
    if '--episodes' in args:
        idx = args.index('--episodes')
        EPISODE_GRID = [int(args[idx + 1])]
        args = args[:idx] + args[idx + 2:]

    # Optional: --depth <d> restricts depth grid to a single value
    if '--depth' in args:
        idx = args.index('--depth')
        DEPTH_GRID = [int(args[idx + 1])]
        args = args[:idx] + args[idx + 2:]

    # Optional: restrict to one category
    if args:
        cat_arg = args[0]
        if cat_arg not in FOLDER_CONFIGS:
            print(f"Unknown category '{cat_arg}'. "
                  f"Choose from: {', '.join(FOLDER_CONFIGS)}")
            sys.exit(1)
        categories = {cat_arg: FOLDER_CONFIGS[cat_arg]}
        LTLM_DIR = os.path.join(LTLM_DIR, cat_arg)
        EVAL_CSV = os.path.join(LTLM_DIR, 'evaluation_LTL4_seperately.csv')
        os.makedirs(LTLM_DIR, exist_ok=True)
    else:
       
        categories = FOLDER_CONFIGS
        EVAL_CSV = os.path.join(LTLM_DIR, 'evaluation_LTL4_seperately.csv')
        os.makedirs(LTLM_DIR, exist_ok=True)
        

    # ── Step 1: version the current algorithm ───────────────────────────────
    algo_hash = compute_algo_hash()
    archive_algo(algo_hash)
    print(f"\n  Algorithm hash : {algo_hash}")
    print(f"  Evaluation CSV : {EVAL_CSV}")
    if subset:
        print(f"  Mode           : SUBSET (first 3 files per category)")

    # ── Step 2: load what's already done ────────────────────────────────────
    done_set, _ = load_existing_results()
    print(f"  Already done   : {len(done_set)} combos (across all hashes)")

    # ── Step 3: load Scarlet cache ──────────────────────────────────────────
    scarlet_cache = load_scarlet_cache()
    print(f"  Scarlet cache  : {len(scarlet_cache)} entries")

    # ── Step 4: run ─────────────────────────────────────────────────────────
    t_start = time.time()
    new_rows = run_evaluation(
        categories, EPISODE_GRID, DEPTH_GRID,
        algo_hash, done_set, scarlet_cache,
        subset=subset, single_file=single_file,
    )
    total_t = time.time() - t_start

    print(f"\n  Done. {new_rows} new rows added in {total_t/60:.1f} min.")
    print(f"  Results: {EVAL_CSV}")

    if new_rows > 0:
        print()
        print_summary(algo_hash)
