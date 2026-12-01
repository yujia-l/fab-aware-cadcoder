"""Build matched B1/M1 SFT sets from Checker V2 labels; no CAD execution.

  python code/build_training_sets.py --labels results/train_high_v2/fab_dataset.csv

Writes to --out (default data/matched_v2/): b1_train_<n>.jsonl and m1_train_<n>.jsonl (one CAD-Coder
{"messages": [...]} row per line, the format training/qlora_train.py reads), the two manifests,
complexity_matching_stats.csv and matching_summary.json.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def uid(item):
    return Path(item['model_path']).name.replace('.pth', '')


def prompt(item):
    return next(m['content'] for m in item['messages'] if m['role'] == 'user')


def prompt_key(item):
    return ' '.join(prompt(item).split())


def bool_column(series):
    return series.astype('string').str.strip().str.lower().map({'true': True, 'false': False, '1': True, '0': False, '1.0': True, '0.0': False}).astype('boolean')


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def quantile_bins(values, groups):
    # Keep equal integer counts in the same bin. Repeated boundaries are collapsed.
    edges = np.unique(np.quantile(values, np.arange(1, groups) / groups))
    edges = edges[edges < values.max()]
    return np.searchsorted(edges, values, side='left') + 1, edges.tolist()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', default='data/cad_data_train_high.json')
    p.add_argument('--labels', default='work/train_high_gt/fab_dataset.csv')
    p.add_argument('--test', default='data/cad_data_test_cot.json')
    p.add_argument('--out', default='data/matched_v2')
    p.add_argument('--n', type=int, default=1000)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    if a.n <= 0 or a.seed < 0:
        raise ValueError('n must be positive and seed nonnegative')
    raw, test = load_json(a.data), load_json(a.test)
    df = pd.read_csv(a.labels, dtype={'uid': 'string'})
    required = {'idx','uid','status','n_ops_total','n_faces','checker_version','fab_ok_nosupport','fab_ok_support','fab_error'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required - set(df.columns)}')
    if df.idx.isna().any() or not (df.idx % 1 == 0).all() or not df.idx.between(0, len(raw)-1).all():
        raise ValueError('Invalid original row indices')
    df['idx'] = df.idx.astype(int)
    if df.idx.duplicated().any() or df.uid.duplicated().any():
        raise ValueError('Duplicate label indices or model IDs')
    if any(str(r.uid) != uid(raw[r.idx]) for r in df.itertuples()):
        raise ValueError('CSV IDs do not match source data')
    ok = df.status.eq('ok')
    if not df.loc[ok, 'checker_version'].eq('v2').all():
        raise ValueError('Non-V2 or missing checker version on successful CAD rows')
    for c in ['n_ops_total','n_faces']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df['pass_no'] = bool_column(df.fab_ok_nosupport)
    df['pass_support'] = bool_column(df.fab_ok_support)
    df['checker_error'] = df.fab_error.fillna('').astype(str).str.strip().ne('')
    df['prompt_chars'] = [len(prompt(raw[i])) for i in df.idx]
    valid_complexity = np.isfinite(df[['n_ops_total','n_faces']]).all(axis=1) & (df.n_ops_total >= 0) & (df.n_faces > 0)
    test_ids = {uid(x) for x in test}
    test_prompts = {prompt_key(x) for x in test}
    leakage = df.uid.isin(test_ids) | pd.Series([prompt_key(raw[i]) in test_prompts for i in df.idx], index=df.index)
    pool = df.loc[ok & valid_complexity & ~leakage].copy().sort_values('idx').reset_index(drop=True)
    if len(pool) < a.n:
        raise ValueError('Insufficient eligible examples')
    pool['op_bin'], op_edges = quantile_bins(pool.n_ops_total.to_numpy(), 5)
    pool['face_bin'], face_edges = quantile_bins(pool.n_faces.to_numpy(), 3)
    printable = pool.loc[pool.pass_no.fillna(False) & ~pool.checker_error]
    if len(printable) < a.n:
        raise ValueError(f'Only {len(printable)} printable examples; need {a.n}')
    rng_m1, rng_b1 = [np.random.default_rng(s) for s in np.random.SeedSequence(a.seed).spawn(2)]
    m1 = printable.iloc[rng_m1.choice(len(printable), a.n, replace=False)].copy()
    counts = m1.groupby(['op_bin','face_bin']).size()
    parts = []
    for (ob, fb), count in counts.items():
        group = pool.loc[(pool.op_bin == ob) & (pool.face_bin == fb)]
        # No printability-based selection in B1; overlap with M1 is allowed.
        parts.append(group.iloc[rng_b1.choice(len(group), int(count), replace=False)])
    b1 = pd.concat(parts, ignore_index=True)
    b1 = b1.iloc[rng_b1.permutation(len(b1))].reset_index(drop=True)
    m1 = m1.reset_index(drop=True)
    assert len(b1) == len(m1) == a.n
    assert b1.uid.is_unique and m1.uid.is_unique
    assert m1.pass_no.fillna(False).all() and not m1.checker_error.any()
    assert b1.groupby(['op_bin','face_bin']).size().equals(m1.groupby(['op_bin','face_bin']).size())
    assert not (set(b1.uid) | set(m1.uid)) & test_ids
    stats = {}
    for c in ['n_ops_total','n_faces','prompt_chars']:
        ks = ks_2samp(b1[c], m1[c])
        stats[c] = {'B1_mean': float(b1[c].mean()), 'M1_mean': float(m1[c].mean()), 'KS_D': float(ks.statistic)}
    def profile(frame):
        return {'n': len(frame), 'no_support_pass': int(frame.pass_no.fillna(False).sum()),
                'support_pass': int(frame.pass_support.fillna(False).sum()),
                'checker_errors': int(frame.checker_error.sum()),
                'unknown_no_support_label': int((frame.pass_no.isna() | frame.checker_error).sum())}
    report = {'seed': a.seed, 'input_labels': len(df), 'successful_CAD': int(ok.sum()),
              'excluded_test_id_or_exact_prompt': int(leakage.sum()), 'eligible_pool': profile(pool),
              'eligible_M1': len(printable), 'B1': profile(b1), 'M1': profile(m1),
              'overlap': len(set(b1.uid) & set(m1.uid)), 'operation_quantile_edges': op_edges,
              'face_quantile_edges': face_edges, 'occupied_strata': len(pool.groupby(['op_bin','face_bin'])),
              'matched_strata': len(counts), 'complexity': stats,
              'source_sha256': {str(path): hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in [a.data,a.labels,a.test]}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in [('b1',b1),('m1',m1)]:
        records = [raw[i] for i in frame.idx]
        # JSONL, one example per line: the format training/qlora_train.py expects
        with open(out / f'{name}_train_{a.n}.jsonl', 'w', encoding='utf-8') as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
        frame.to_csv(out / f'{name}_manifest.csv', index=False)
    table = pd.concat([pool.groupby(['op_bin','face_bin']).size().rename('pool'),
                       printable.groupby(['op_bin','face_bin']).size().rename('printable_pool'),
                       b1.groupby(['op_bin','face_bin']).size().rename('B1'),
                       m1.groupby(['op_bin','face_bin']).size().rename('M1')], axis=1).fillna(0).astype(int)
    table.to_csv(out / 'complexity_matching_stats.csv')
    write_json(out / 'matching_summary.json', report)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
