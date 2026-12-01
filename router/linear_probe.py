# Linear probe router: logistic regression on a question representation (MiniLM, BGE-large, or 8B hidden
# states), with one sigmoid output per model. Scored the same way as the MLP probe.
# Writes results/linear/<feature>/.
#     python -m router.linear_probe [minilm|bge|hidden]
import json
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score

from . import common as cm

DATA, RESULTS = cm.DATA, cm.RESULTS

MODELS = ['llama-8b', 'llama-70b']   # cheapest first, routing picks the first model over threshold
K = len(MODELS)
SEED = 0
EPOCHS, LR = 300, 1e-2
WEIGHT_DECAYS = [1e-4, 1e-3, 1e-2, 1e-1]   # picked on the validation split
TARGET_GAP, TARGET_COST = 3.0, 0.40
RULES = {'threshold': (cm.route, None), 'gain': (cm.route_gain, cm.GAIN_TS), 'cost-aware': (cm.route_value, cm.VALUE_TS)}


def train(X, Y, weight_decay):
    # Full-batch Adam on a single Linear layer. Loss is BCE on each output, summed across models.
    X, Y = torch.tensor(X, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    torch.manual_seed(SEED)
    model = nn.Linear(X.shape[1], K)
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=weight_decay)
    bce = nn.BCEWithLogitsLoss(reduction='none')
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = bce(model(X), Y).sum(1).mean()
        loss.backward()
        opt.step()
    return model


def predict(model, X):
    # (n, K) predicted P(correct) for each model
    with torch.no_grad():
        return torch.sigmoid(model(torch.tensor(X, dtype=torch.float32))).numpy()


def fit(Z, bits, tr, va):
    # Train one probe per weight decay and keep the one with the lowest val loss. Returns (P, wd)
    def val_bce(model):
        P = np.clip(predict(model, Z[va]), 1e-6, 1 - 1e-6)
        return -(bits[va] * np.log(P) + (1 - bits[va]) * np.log(1 - P)).sum(1).mean()
    models = {wd: train(Z[tr], bits[tr], wd) for wd in WEIGHT_DECAYS}
    wd = min(models, key=lambda w: val_bce(models[w]))
    return predict(models[wd], Z), wd


def plot(curves, base, n, feature, path):
    fig, ax = plt.subplots(figsize=(7, 5), facecolor='#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    styles = {'threshold': '-', 'gain': ':', 'cost-aware': '--'}
    for rule, c in curves.items():
        ax.plot(c.cost_frac, c.task_acc, color='#2a78d6', lw=2, ls=styles.get(rule, '-'), label=f'linear probe, {rule} rule')
    for label, p in base.items():
        ax.plot(p['cost_frac'], p['task_acc'], 'o', ms=8, color='#0b0b0b')
        ax.annotate(label, (p['cost_frac'], p['task_acc']), xytext=(6, 4), textcoords='offset points',
                    fontsize=9, color='#52514e', bbox=dict(boxstyle='round,pad=0.15', fc='#fcfcfb', ec='none'))
    ax.set_xlabel('cost as fraction of always-expensive (router cost included)', color='#52514e')
    ax.set_ylabel('task accuracy', color='#52514e')
    ax.set_title(f'Linear probe ({feature}): accuracy vs cost on the test split (n={n:,})', color='#0b0b0b', loc='left')
    ax.grid(color='#e6e5e1', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main(feature='minilm'):
    out = RESULTS / 'linear' / feature
    out.mkdir(parents=True, exist_ok=True)
    df = cm.load()
    bits = df[MODELS].to_numpy(int)
    cost = df[[f'cost_{m}' for m in MODELS]].to_numpy(float)
    lat = df[[f'latency_{m}' for m in MODELS]].to_numpy(float)
    tr, va, te = ((df.split == s).to_numpy() for s in ('train', 'val', 'test'))
    X = cm.features(df, feature)
    Z = (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)   # standardize with train statistics
    rc = cm.router_cost(df, feature)                    # cost of computing the representation
    extra = cm.predicted_extra_cost(Z, cost, tr)        # for the cost-aware rule

    # Pick weight decay by validation loss
    P, wd = fit(Z, bits, tr, va)
    inputs = lambda rule: np.column_stack([P, extra]) if rule == 'cost-aware' else P

    # Sweep every rule. Pick t on val (cheapest within 3 pts of always-70B), then use it on test
    b, c, l = bits[te], cost[te], lat[te]
    n = len(b)
    base = {'always-cheap': cm.metrics(np.zeros(n, int), b, c, l),
            'always-expensive': cm.metrics(np.full(n, K - 1), b, c, l),
            'oracle': cm.metrics(cm.oracle_choice(b), b, c, l)}
    curves, points = {}, {}
    for rule, (fn, ts) in RULES.items():
        curves[rule] = cm.sweep(inputs(rule)[te], b, c, l, rule=fn, ts=ts, router_cost=rc[te])
        t = cm.pick_t(cm.sweep(inputs(rule)[va], bits[va], cost[va], lat[va], rule=fn, ts=ts, router_cost=rc[va]),
                      bits[va, -1].mean())
        m = cm.metrics(fn(inputs(rule)[te], t), b, c, l, router_cost=rc[te])
        gap = 100 * (base['always-expensive']['task_acc'] - m['task_acc'])
        points[f'linear, {rule} rule'] = {'t': t, **m, 'acc_gap_pts': gap,
                                          'meets_target': bool(gap <= TARGET_GAP and m['cost_frac'] <= TARGET_COST)}

    only_expensive = (b[:, 0] == 0) & (b[:, 1] == 1)
    summary = {'feature': feature, 'weight_decay': wd,
               'test_auroc_cheap_head': roc_auc_score(b[:, 0], P[te, 0]),
               'test_auroc_expensive_head': roc_auc_score(b[:, 1], P[te, 1]),
               'test_auroc_only_expensive_solves_gain': roc_auc_score(only_expensive, P[te, 1] - P[te, 0]),
               'baselines_test': base, 'operating_points_test': points,
               'mean_gap_to_oracle_curve': {r: cm.oracle_gap(cv, b, c) for r, cv in curves.items()}}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    pd.concat([cv.assign(rule=r) for r, cv in curves.items()]).to_csv(out / 'curves.csv', index=False)

    table = pd.DataFrame({**base, **points}).T[['t', 'task_acc', 'cost_frac', 'routing_acc', 'frac_llama-70b']]
    print(f'{feature}: {n} test questions, weight decay {wd:g}\n')
    print(table.round(3).to_string())
    print('\nmean gap to oracle curve:', {r: round(v, 3) for r, v in summary['mean_gap_to_oracle_curve'].items()})
    plot(curves, base, n, feature, out / 'accuracy_vs_cost.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'minilm')
