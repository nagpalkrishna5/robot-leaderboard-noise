"""How much of a robot leaderboard's order would survive a new set of tasks?

Usage: python3 analyse.py path/to/robodojo-milestone-mix.json
The file is in github.com/robocurve/replicate, papers/bitter-lesson/figure-2.
"""
import json, sys, itertools
import numpy as np
from scipy import stats

def load(path):
    d = json.load(open(path))['counts']
    cfg = sorted({r['config'] for r in d}); tasks = sorted({r['task'] for r in d})
    Y = np.zeros((len(cfg), len(tasks), 20))
    for i, c in enumerate(cfg):
        for j, t in enumerate(tasks):
            v = [r['level_score'] for r in d if r['config'] == c and r['task'] == t for _ in range(r['count'])]
            assert len(v) == 20, (c, t, len(v))
            Y[i, j] = v
    return cfg, tasks, Y

def components(Y):
    """Balanced two-way random effects: model, model-by-task, trial."""
    I, J, n = Y.shape
    cell = Y.mean(2); m = cell.mean(1)
    ms_e = ((Y - cell[:, :, None]) ** 2).sum() / (I * J * (n - 1))
    r = cell - cell.mean(1, keepdims=True) - cell.mean(0, keepdims=True) + cell.mean()
    ms_ab = n * (r ** 2).sum() / ((I - 1) * (J - 1))
    ms_a = n * J * ((m - m.mean()) ** 2).sum() / (I - 1)
    return max(0, (ms_a - ms_ab) / (n * J)), max(0, (ms_ab - ms_e) / n), ms_e

def se_gap(vab, ve, T, k):
    return np.sqrt(2 * (vab / T + ve / (T * k)))

def holm(p):
    rej = np.zeros(len(p), bool)
    for k, i in enumerate(np.argsort(p)):
        if p[i] > .05 / (len(p) - k): break
        rej[i] = True
    return rej

def pair_tests(Y):
    I, J, n = Y.shape; cell = Y.mean(2); m = cell.mean(1); same, new = [], []
    pairs = list(itertools.combinations(range(I), 2))
    for a, b in pairs:
        s = np.sqrt((Y[a].var(1, ddof=1).sum() + Y[b].var(1, ddof=1).sum()) / n) / J
        same.append(2 * stats.norm.sf(abs(m[a] - m[b]) / s))
        new.append(stats.ttest_rel(cell[a], cell[b]).pvalue)
    return pairs, np.array(same), np.array(new)

def summary(Y):
    va, vab, ve = components(Y); pairs, p1, p2 = pair_tests(Y); J, n = Y.shape[1:]
    return dict(n_config=len(Y), var_model=va, var_model_task=vab, var_trial=ve,
        task_share_of_gap_variance=(vab / J) / (vab / J + ve / (J * n)),
        se_gap_same_tasks=100 * np.sqrt(2 * ve / (J * n)), se_gap_new_tasks=100 * se_gap(vab, ve, J, n),
        pairs=len(pairs), separated_same=int((p1 < .05).sum()), separated_same_holm=int(holm(p1).sum()),
        separated_new=int((p2 < .05).sum()), separated_new_holm=int(holm(p2).sum()))

def main(path):
    cfg, tasks, Y = load(path); I, J, n = Y.shape
    cell = Y.mean(2); m = cell.mean(1); o = np.argsort(-m)
    rng = np.random.default_rng(0); B = 20000
    F = np.empty((B, I)); R = np.empty((B, I))
    for b in range(B):
        s = np.take_along_axis(Y, rng.integers(0, n, (I, J, n)), 2).mean(2)
        F[b] = s.mean(1); R[b] = s[:, rng.integers(0, J, J)].mean(1)
    rk = lambda M: np.percentile((-M).argsort(1).argsort(1) + 1, [2.5, 97.5], 0)
    fr, rr = rk(F), rk(R); ci = 100 * np.percentile(F, [2.5, 97.5], 0)
    out = dict(source='robocurve/replicate, papers/bitter-lesson/figure-2/robodojo-milestone-mix.json', tasks=tasks,
      configs=[dict(config=cfg[i], score=round(100 * m[i], 2), ci_same=[round(x, 2) for x in ci[:, i]],
        by_task=[round(100 * x, 2) for x in cell[i]], sd2_by_task=[round(1e4 * x, 1) for x in Y[i].var(1, ddof=1)],
        rank_same=[int(x) for x in fr[:, i]], rank_new=[int(x) for x in rr[:, i]]) for i in o], all=summary(Y))
    _, vab, ve = components(Y)
    out['allocation'] = [dict(tasks=T, trials_per_task=k, total=T * k, se_gap=round(100 * se_gap(vab, ve, T, k), 2))
        for T, k in [(6, 20), (6, 40), (6, 200), (12, 10), (20, 6), (30, 4), (40, 3)]]
    # one configuration per model: the highest scoring one
    best = {}
    for i in o: best.setdefault(cfg[i].split('|')[0], i)
    keep = sorted(best.values()); out['one_per_model'] = summary(Y[keep]) | dict(configs=[cfg[i] for i in keep])
    out['drop_one_task'] = {t: summary(np.delete(Y, j, 1)) for j, t in enumerate(tasks)}
    # known-answer check: simulate tables with these components, re-estimate
    va, _, _ = components(Y); est = []; cover = {'same_se_on_new_tasks': 0, 't_on_new_tasks': 0}; N = 4000
    for _ in range(N):
        a = rng.normal(0, va ** .5, (I, 1)); ab = rng.normal(0, vab ** .5, (I, J)); a[1] = a[0]
        Z = a[:, :, None] + ab[:, :, None] + rng.normal(0, ve ** .5, (I, J, n)); c = Z.mean(2)
        est.append(components(Z)[1:])
        diff = c[0].mean() - c[1].mean()
        cover['same_se_on_new_tasks'] += abs(diff) < 1.96 * np.sqrt(2 * ve / (J * n))
        cover['t_on_new_tasks'] += stats.ttest_rel(c[0], c[1]).pvalue >= .05
    est = np.array(est)
    out['simulation'] = dict(true_model_task=vab, est_model_task_mean=est[:, 0].mean(), est_model_task_90=list(np.percentile(est[:, 0], [5, 95])),
        true_trial=ve, est_trial_mean=est[:, 1].mean(), coverage={k: v / N for k, v in cover.items()})
    json.dump(out, open('results.json', 'w'), indent=1, default=float)
    return out

if __name__ == '__main__':
    r = main(sys.argv[1])
    print(json.dumps({k: v for k, v in r.items() if k not in ('configs', 'drop_one_task')}, indent=1, default=float))
    for c in r['configs']: print(c['config'], c['score'], c['ci_same'], 'rank', c['rank_same'], c['rank_new'], c['by_task'])
    for t, s in r['drop_one_task'].items(): print('drop', t, round(s['se_gap_new_tasks'], 2), round(s['task_share_of_gap_variance'], 2), s['separated_new_holm'], s['separated_new'])
