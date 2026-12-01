# Evaluate the prompted router (data/prompted.jsonl) the same way as the probes. The router's own API cost
# is added to every question. t is picked on val and results are on test. There's no cost-aware rule here
# since the prompted router doesn't have a representation to predict costs from.
# Writes results/prompted/.
#     python -m router.prompted_eval
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from . import common as cm

OUT = cm.RESULTS / 'prompted'
RULES = {'threshold': (cm.route, None), 'gain': (cm.route_gain, cm.GAIN_TS)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = cm.load()
    pr = pd.read_json(cm.DATA / 'prompted.jsonl', lines=True).set_index('qid').reindex(df.index)
    va, te = ((df.split == s).to_numpy() for s in ('val', 'test'))   # the router was run on val and test only
    bits = df[cm.MODELS].to_numpy(int)
    cost = df[[f'cost_{m}' for m in cm.MODELS]].to_numpy(float)
    lat = df[[f'latency_{m}' for m in cm.MODELS]].to_numpy(float)
    P = pr[[f'p_{m}' for m in cm.MODELS]].to_numpy()
    rc = pr['router_cost'].fillna(0).to_numpy()   # 4 API calls per question

    # Baselines on the test rows (no router cost)
    b, c, l = bits[te], cost[te], lat[te]
    n = len(b)
    base = {'always-cheap': cm.metrics(np.zeros(n, int), b, c, l),
            'always-expensive': cm.metrics(np.ones(n, int), b, c, l),
            'oracle': cm.metrics(cm.oracle_choice(b), b, c, l)}

    # Curves on test (router cost included), t picked on val
    curves, points = {}, {}
    for rule, (fn, ts) in RULES.items():
        curves[rule] = cm.sweep(P[te], b, c, l, rule=fn, ts=ts, router_cost=rc[te])
        t = cm.pick_t(cm.sweep(P[va], bits[va], cost[va], lat[va], rule=fn, ts=ts, router_cost=rc[va]),
                      bits[va, -1].mean())
        m = cm.metrics(fn(P[te], t), b, c, l, router_cost=rc[te])
        gap = 100 * (base['always-expensive']['task_acc'] - m['task_acc'])
        points[f'prompted, {rule} rule'] = {'t': t, **m, 'acc_gap_pts': gap,
                                            'meets_target': bool(gap <= cm.TARGET_GAP and m['cost_frac'] <= cm.TARGET_COST)}

    only_expensive = (b[:, 0] == 0) & (b[:, 1] == 1)
    summary = {'router_cost_frac': rc[te].sum() / c[:, -1].sum(),
               'test_auroc_cheap_head': roc_auc_score(b[:, 0], P[te, 0]),
               'test_auroc_expensive_head': roc_auc_score(b[:, 1], P[te, 1]),
               'test_auroc_only_expensive_solves_gain': roc_auc_score(only_expensive, P[te, 1] - P[te, 0]),
               'baselines_test': base, 'operating_points_test': points,
               'mean_gap_to_oracle_curve': {r: cm.oracle_gap(cv, b, c) for r, cv in curves.items()}}
    (OUT / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    pd.concat([cv.assign(rule=r) for r, cv in curves.items()]).to_csv(OUT / 'curves.csv', index=False)

    table = pd.DataFrame({**base, **points}).T[['t', 'task_acc', 'cost_frac', 'routing_acc', 'frac_llama-70b']]
    print(f"{n} test questions. Router cost = {100 * summary['router_cost_frac']:.1f}% of always-70B cost.")
    print(f"test AUROC: 8B {summary['test_auroc_cheap_head']:.3f}, 70B {summary['test_auroc_expensive_head']:.3f}\n")
    print(table.round(3).to_string())
    print('\nmean gap to oracle curve:', {r: round(v, 3) for r, v in summary['mean_gap_to_oracle_curve'].items()})

    # Plot
    fig, ax = plt.subplots(figsize=(7, 5), facecolor='#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    ax.plot(curves['threshold'].cost_frac, curves['threshold'].task_acc, color='#2a78d6', lw=2, label='prompted router, threshold rule')
    ax.plot(curves['gain'].cost_frac, curves['gain'].task_acc, color='#2a78d6', lw=2, ls=':', label='prompted router, gain rule')
    for label, p in base.items():
        ax.plot(p['cost_frac'], p['task_acc'], 'o', ms=8, color='#0b0b0b')
        ax.annotate(label, (p['cost_frac'], p['task_acc']), xytext=(6, 4), textcoords='offset points', fontsize=9, color='#52514e')
    ax.set_xlabel('cost as fraction of always-expensive (router cost included)', color='#52514e')
    ax.set_ylabel('task accuracy', color='#52514e')
    ax.set_title(f'Prompted router (Llama 8B, forced-choice): accuracy vs cost on test (n={n:,})', color='#0b0b0b', loc='left')
    ax.grid(color='#e6e5e1', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / 'accuracy_vs_cost.png', dpi=150)


if __name__ == '__main__':
    main()
