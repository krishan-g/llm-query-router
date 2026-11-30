# Evaluate the prompted router (results/prompted.jsonl) with the same sweep, rules and baselines as
# the probes. The router's own API cost is added to every query's cost, as the proposal requires.
# Picks t on the val split (cheapest t within TARGET_GAP of always-70B), reports on test.
# Writes results/prompted/curve.csv and results/prompted/accuracy_vs_cost.png.
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import linear_probe as lp
from linear_probe import MODELS, K, ROOT, THRESHOLDS, TARGET_GAP, TARGET_COST, SEED, route, oracle_choice

OUT = ROOT / 'prompted'
GAIN_TS = np.round(np.arange(-1, 1 + 0.005, 0.01), 6)


def route_gain(P, t):
    # Expensive model only when the predicted gain P(70B) - P(8B) exceeds t
    return ((P[:, 1] - P[:, 0] > t) | (t <= -1)).astype(int)


def evaluate(choice, bits, cost, router_cost):
    # Same as linear_probe.evaluate but the router's own cost is paid on every query
    rows = np.arange(len(choice))
    return {'acc': bits[rows, choice].mean(),
            'cost_frac': (cost[rows, choice].sum() + router_cost.sum()) / cost[:, -1].sum(),
            'routing_acc': (choice == oracle_choice(bits)).mean(),
            'frac_expensive': (choice == K - 1).mean()}


def curve(rule, ts, P, bits, cost, router_cost):
    return pd.DataFrame([{'t': t, **evaluate(rule(P, t), bits, cost, router_cost)} for t in ts])


def main():
    OUT.mkdir(exist_ok=True)
    labels = pd.read_csv(ROOT / 'labels.csv').join(pd.read_csv(ROOT / 'splits.csv').set_index('qid'), on='qid').set_index('qid')
    pr = pd.read_json(ROOT / 'prompted.jsonl', lines=True).set_index('qid')
    D = {}
    for s in ('val', 'test'):
        ids = pr.index[pr.index.map(labels.split.get) == s]
        D[s] = dict(P=pr.loc[ids, [f'p_{m}' for m in MODELS]].to_numpy(),
                    bits=labels.loc[ids, MODELS].to_numpy(),
                    cost=labels.loc[ids, [f'cost_{m}' for m in MODELS]].to_numpy(),
                    rc=pr.loc[ids, 'router_cost'].to_numpy(),
                    qlen=labels.loc[ids, 'question'].str.len().to_numpy())
    te = D['test']
    n = len(te['bits'])
    zero = np.zeros(n)

    # Curves on test for both rules, with router cost charged
    curves = {'threshold': curve(route, THRESHOLDS, te['P'], te['bits'], te['cost'], te['rc']),
              'gain': curve(route_gain, GAIN_TS, te['P'], te['bits'], te['cost'], te['rc'])}
    pd.concat([c.assign(rule=r) for r, c in curves.items()]).to_csv(OUT / 'curve.csv', index=False)

    # Baselines on the same test rows (no router cost)
    points = {'always-cheap': evaluate(np.zeros(n, int), te['bits'], te['cost'], zero),
              'always-expensive': evaluate(np.full(n, K - 1), te['bits'], te['cost'], zero),
              'oracle': evaluate(oracle_choice(te['bits']), te['bits'], te['cost'], zero)}
    u = np.random.default_rng(SEED).random(n)
    rand = pd.DataFrame([{'t': f, **evaluate(np.where(u < f, K - 1, 0), te['bits'], te['cost'], zero)} for f in THRESHOLDS])
    rank = pd.Series(te['qlen']).rank(pct=True).to_numpy()
    length = pd.DataFrame([{'t': f, **evaluate(np.where(rank > 1 - f, K - 1, 0), te['bits'], te['cost'], zero)} for f in THRESHOLDS])

    # t* chosen on val: cheapest t within TARGET_GAP points of always-70B, then applied to test
    exp_val = D['val']['bits'][:, 1].mean()
    rows = dict(points)
    for name, rule, ts in (('threshold', route, THRESHOLDS), ('gain', route_gain, GAIN_TS)):
        cv = curve(rule, ts, D['val']['P'], D['val']['bits'], D['val']['cost'], D['val']['rc'])
        ok = cv[cv.acc >= exp_val - TARGET_GAP / 100]
        t_star = ok.loc[ok.cost_frac.idxmin(), 't']
        rows[f'prompted, {name} rule (t*={t_star:g})'] = evaluate(rule(te['P'], t_star), te['bits'], te['cost'], te['rc'])
        under = curves[name][curves[name].cost_frac <= TARGET_COST]
        if len(under):
            rows[f'prompted, {name} rule @ cost<={TARGET_COST:.0%}'] = under.loc[under.acc.idxmax()].drop('t').to_dict()

    table = pd.DataFrame(rows).T[['acc', 'cost_frac', 'routing_acc', 'frac_expensive']]
    auc = {m: roc_auc_score(te['bits'][:, i], te['P'][:, i]) for i, m in enumerate(MODELS)}
    print(f"{n} test questions. Router cost = {100 * te['rc'].sum() / te['cost'][:, 1].sum():.1f}% of always-70B cost.")
    print(f"test AUROC: {auc}\n")
    print(table.round(3).to_string())

    # Plot
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 5), facecolor='#fcfcfb')
    ax.set_facecolor('#fcfcfb')
    ax.plot(curves['threshold'].cost_frac, curves['threshold'].acc, color='#2a78d6', lw=2, label='prompted router, threshold rule')
    ax.plot(curves['gain'].cost_frac, curves['gain'].acc, color='#2a78d6', lw=2, ls=':', label='prompted router, gain rule')
    ax.plot(rand.cost_frac, rand.acc, color='#eb6834', lw=2, label='random')
    ax.plot(length.cost_frac, length.acc, color='#1baf7a', lw=2, label='length heuristic')
    for label, p in points.items():
        ax.plot(p['cost_frac'], p['acc'], 'o', ms=8, color='#0b0b0b')
        ax.annotate(label, (p['cost_frac'], p['acc']), xytext=(6, 4), textcoords='offset points', fontsize=9, color='#52514e')
    ax.set_xlabel('cost as fraction of always-expensive (router cost included)', color='#52514e')
    ax.set_ylabel('task accuracy', color='#52514e')
    ax.set_title('Prompted router (Llama 8B, forced-choice): accuracy vs cost on test', color='#0b0b0b', loc='left')
    ax.grid(color='#e6e5e1', lw=0.8)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / 'accuracy_vs_cost.png', dpi=150)


if __name__ == '__main__':
    main()
