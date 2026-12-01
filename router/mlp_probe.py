"""
MLP probe router: question representation -> one hidden layer -> P(model answers correctly) for each model.
Trained with binary cross entropy and Adam. We pick hyperparameters with a grid search on val, then train the
best setting with 3 seeds and average them.

Works on any of the three representations (MiniLM, BGE-large, or the 8B's hidden states) and scores the
threshold, gain, and cost-aware routing rules.

    python -m router.mlp_probe [minilm|bge|hidden]      writes results/mlp/<feature>/
"""
import itertools
import json
import sys
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from .common import (
    RESULTS,
    ENCODERS,
    GAIN_TS,
    MODELS,
    SEED,
    SPLIT,
    TARGET_COST,
    TARGET_GAP,
    embed_latency,
    features,
    load,
    metrics,
    oracle_choice,
    oracle_gap,
    pick_t,
    predicted_extra_cost,
    route,
    route_gain,
    route_value,
    router_cost,
    sweep,
    VALUE_TS,
)

OUT = RESULTS / 'mlp'
GRID = {'hidden': [32, 64, 128], 'lr': [1e-3, 3e-3], 'weight_decay': [0.0, 1e-4, 1e-3], 'dropout': [0.1, 0.3]}
SEEDS = [0, 1, 2]
EPOCHS, PATIENCE, BATCH = 300, 20, 32


def bce_summed(logits, Y):
    """
    Computes training loss: binary cross-entropy for each output, summed over the models and
    averaged over the questions in batch.
    """
    return nn.functional.binary_cross_entropy_with_logits(logits, Y, reduction='none').sum(1).mean()


def train(X, Y, Xv, Yv, hidden, lr, weight_decay, dropout, seed):
    """
    Train one MLP probe and return (network, best validation loss).

    The network is Linear -> ReLU -> Dropout -> Linear with one output (logit) per model, trained
    with Adam on mini-batches of the training set (X, Y).
    """
    torch.manual_seed(seed)
    X, Y, Xv, Yv = (torch.tensor(a, dtype=torch.float32) for a in (X, Y, Xv, Yv))
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, Y.shape[1]))
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    best, best_state, bad = float('inf'), None, 0
    for _ in range(EPOCHS):
        net.train()
        for b in torch.randperm(len(X), generator=g).split(BATCH):
            opt.zero_grad()
            bce_summed(net(X[b]), Y[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            v = bce_summed(net(Xv), Yv).item()
        if v < best - 1e-5:
            best, bad = v, 0
            best_state = {k: t.clone() for k, t in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    net.load_state_dict(best_state)
    net.eval()
    return net, best


def predict(nets, X):
    """
    Return P(model answers correctly) for every row of X.
    """
    X = torch.tensor(X, dtype=torch.float32)
    with torch.no_grad():
        return np.mean([torch.sigmoid(n(X)).numpy() for n in nets], axis=0)


def save_probe(path, feature, nets, mu, sd, hp):
    """
    Save the trained probe (all 3 seeds and the standardization) so we don't have to retrain.
    """
    torch.save({'feature': feature, 'hp': hp, 'mu': mu, 'sd': sd,
                'states': [n.state_dict() for n in nets]}, path)


def load_probe(feature):
    """
    Load a probe saved by main(). Returns (nets, mu, sd).
    """
    ck = torch.load(OUT / feature / 'probe.pt', weights_only=False)
    hp, nets = ck['hp'], []
    for state in ck['states']:
        dim, k = state['0.weight'].shape[1], state['3.weight'].shape[0]
        net = nn.Sequential(nn.Linear(dim, hp['hidden']), nn.ReLU(), nn.Dropout(hp['dropout']), nn.Linear(hp['hidden'], k))
        net.load_state_dict(state)
        nets.append(net.eval())
    return nets, ck['mu'], ck['sd']


def main(feature='minilm'):
    """
    Run the MLP probe experiment on one question representation and write results/mlp/<feature>/.

    1. Load pilot data and the representation, and standardize it.
    2. Search hyperparameters by validation loss, train best settings with every seed, save the probe.
    3. Measure the router's latency (only for the sentence encoders, since hidden states need the 8B).
    4. Sweep thresholds for the three routing rules, charging the router's own cost.
    5. Compute test baselines: always routes to cheap, always routes to expensive, oracle, random, length heuristic.
    6. Pick each rule's threshold on val and use it on test.
    7. Save results.
    """
    out = OUT / feature
    out.mkdir(parents=True, exist_ok=True)
    df = load()
    X = features(df, feature)
    rc = router_cost(df, feature)
    C = df[MODELS].to_numpy(int)
    K = df[[f'cost_{m}' for m in MODELS]].to_numpy(float)
    L = df[[f'latency_{m}' for m in MODELS]].to_numpy(float)
    S = {s: (df.split == s).to_numpy() for s in SPLIT}
    print({s: int(m.sum()) for s, m in S.items()})

    mu, sd = X[S['train']].mean(0), X[S['train']].std(0) + 1e-6
    Z = (X - mu) / sd
    tr, va, te = S['train'], S['val'], S['test']

    grid = []
    for values in itertools.product(*GRID.values()):
        hp = dict(zip(GRID, values))
        _, v = train(Z[tr], C[tr], Z[va], C[va], seed=0, **hp)
        grid.append({**hp, 'val_bce': v})
    grid = pd.DataFrame(grid).sort_values('val_bce')
    hp = grid.iloc[0][list(GRID)].to_dict()
    hp['hidden'] = int(hp['hidden'])
    print('best hyper-parameters:', hp)
    nets = [train(Z[tr], C[tr], Z[va], C[va], seed=s, **hp)[0] for s in SEEDS]
    save_probe(out / 'probe.pt', feature, nets, mu, sd, hp)
    P = predict(nets, Z)

    router_lat = 0.0
    if feature in ENCODERS:
        router_lat = embed_latency(df.text[te].sample(200, random_state=SEED).tolist(), feature)
    t0 = time.perf_counter()
    for _ in range(100):
        predict(nets, Z[:1])
    router_lat += (time.perf_counter() - t0) / 100

    # cost-aware rule also needs the 70B's predicted extra cost
    P3 = np.column_stack([P, predicted_extra_cost(Z, K, tr)])
    curves = {s: sweep(P[S[s]], C[S[s]], K[S[s]], L[S[s]], router_lat, router_cost=rc[S[s]])
              for s in ('val', 'test')}
    gain_curves = {s: sweep(P[S[s]], C[S[s]], K[S[s]], L[S[s]], router_lat, rule=route_gain, ts=GAIN_TS,
                            router_cost=rc[S[s]])
                   for s in ('val', 'test')}
    value_curves = {s: sweep(P3[S[s]], C[S[s]], K[S[s]], L[S[s]], router_lat, rule=route_value, ts=VALUE_TS,
                             router_cost=rc[S[s]])
                    for s in ('val', 'test')}

    Ct, Kt, Lt = C[te], K[te], L[te]
    n = len(Ct)
    base = {'always_cheapest': metrics(np.zeros(n, int), Ct, Kt, Lt),
            'always_most_expensive': metrics(np.full(n, len(MODELS) - 1), Ct, Kt, Lt),
            'oracle': metrics(oracle_choice(Ct), Ct, Kt, Lt)}
    rand = pd.concat([sweep(np.random.default_rng(s).uniform(size=(n, len(MODELS))), Ct, Kt, Lt)
                      for s in range(20)]).groupby('t', as_index=False).mean()
    train_len = np.sort(df.text[tr].str.len().to_numpy())
    pct = np.searchsorted(train_len, df.text[te].str.len().to_numpy(), side='right') / (len(train_len) + 1)
    length = sweep(np.stack([1 - pct, np.ones(n)], 1), Ct, Kt, Lt)

    acc_exp_val = C[va, -1].mean()

    def operating_point(curve_val, rule, Pin):
        """
        Pick a threshold on the validation curve with pick_t and return test metrics at that
        threshold, plus accuracy gap to always-most-expensive (in points), and whether the target is met
        """
        t = pick_t(curve_val, acc_exp_val)
        if t is None:
            return None
        m = metrics(rule(Pin[te], t), Ct, Kt, Lt, router_lat, rc[te])
        m['t'] = t
        m['acc_gap_pts'] = 100 * (base['always_most_expensive']['task_acc'] - m['task_acc'])
        m['meets_target'] = bool(m['acc_gap_pts'] <= TARGET_GAP + 1e-9 and m['cost_frac'] <= TARGET_COST)
        return m

    at = operating_point(curves['val'], route, P)
    at_gain = operating_point(gain_curves['val'], route_gain, P)
    at_value = operating_point(value_curves['val'], route_value, P3)

    from sklearn.metrics import roc_auc_score
    only_expensive = (Ct[:, 0] == 0) & (Ct[:, 1] == 1)
    summary = {
        'feature': feature,
        'split_sizes': {s: int(m.sum()) for s, m in S.items()},
        'hyperparameters': hp,
        'router_cost_frac': float(rc[te].sum() / Kt[:, -1].sum()),
        'test_auroc_cheap_head': float(roc_auc_score(Ct[:, 0], P[te, 0])),
        'test_auroc_expensive_head': float(roc_auc_score(Ct[:, 1], P[te, 1])),
        'test_auroc_only_expensive_solves_gain': float(roc_auc_score(only_expensive, P[te, 1] - P[te, 0])),
        'baselines_test': base,
        'mlp_test_at_t_star': at,
        'mlp_gain_rule_test_at_t_star': at_gain,
        'mlp_cost_aware_rule_test_at_t_star': at_value,
        'mlp_test_mean_gap_to_oracle_curve': oracle_gap(curves['test'], Ct, Kt),
        'mlp_gain_rule_test_mean_gap_to_oracle_curve': oracle_gap(gain_curves['test'], Ct, Kt),
        'mlp_cost_aware_rule_test_mean_gap_to_oracle_curve': oracle_gap(value_curves['test'], Ct, Kt),
        'random_test_mean_gap_to_oracle_curve': oracle_gap(rand, Ct, Kt),
        'length_test_mean_gap_to_oracle_curve': oracle_gap(length, Ct, Kt),
    }
    (out / 'summary.json').write_text(json.dumps(summary, indent=2, default=float))
    pd.concat([c.assign(split=s, rule=rule) for rule, cs in (('threshold', curves), ('gain', gain_curves), ('cost-aware', value_curves))
               for s, c in cs.items()]).to_csv(out / 'curves.csv', index=False)
    grid.to_csv(out / 'grid.csv', index=False)

    orc = oracle_choice(Ct)
    queries = pd.DataFrame({'qid': df.index[te], 'dataset': df.dataset[te].values, 'subject': df.subject[te].values,
                            'p_cheap_correct': P[te, 0], 'p_expensive_correct': P[te, 1],
                            'oracle': np.array(MODELS)[orc]})
    for rule, fn, Pin, m in (('threshold', route, P, at), ('gain', route_gain, P, at_gain),
                             ('cost-aware', route_value, P3, at_value)):
        if m is None:
            continue
        ch = fn(Pin[te], m['t'])
        queries[f'chosen_{rule}'] = np.array(MODELS)[ch]
        queries[f'outcome_{rule}'] = np.select([~Ct.any(1), ch == orc, ch < orc],
                                               ['no model solves', 'optimal', 'under-routed'], 'over-routed')
    queries.to_csv(out / 'test_queries.csv', index=False)

    plot(out, feature, curves['test'], gain_curves['test'], value_curves['test'], rand, length, base, n)

    print(f"\n{feature}: test n={n}")
    for k, v in base.items():
        print(f"  {k:24s} acc {v['task_acc']:.3f}  cost {v['cost_frac']:.3f}")
    for label, m in (('MLP, threshold rule', at), ('MLP, gain rule', at_gain), ('MLP, cost-aware rule', at_value)):
        if m:
            print(f"  {label:24s} acc {m['task_acc']:.3f}  cost {m['cost_frac']:.3f}  t*={m['t']:.2f}  "
                  f"gap {m['acc_gap_pts']:.1f} pts  routing acc {m['routing_acc']:.3f}  "
                  f"to 70B {m['frac_llama-70b']:.2f}  meets target: {m['meets_target']}")
        else:
            print(f'  {label}: no threshold on validation came within the target gap')
    print(f"  mean gap to oracle curve: MLP threshold {summary['mlp_test_mean_gap_to_oracle_curve']:.3f}, "
          f"MLP gain {summary['mlp_gain_rule_test_mean_gap_to_oracle_curve']:.3f}, "
          f"MLP cost-aware {summary['mlp_cost_aware_rule_test_mean_gap_to_oracle_curve']:.3f}, "
          f"length {summary['length_test_mean_gap_to_oracle_curve']:.3f}, "
          f"random {summary['random_test_mean_gap_to_oracle_curve']:.3f}")


def plot(out, feature, mlp, mlp_gain, mlp_value, rand, length, base, n):
    """
    Plot the test-set accuracy-vs-cost figure and save it to out/accuracy_vs_cost.png.
    """
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    ax.grid(True, color='#e6e5e0')
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.plot(mlp.cost_frac, mlp.task_acc, color='#eb6834', lw=2, label='MLP probe, threshold rule')
    ax.plot(mlp_gain.cost_frac, mlp_gain.task_acc, color='#2a78d6', lw=2, label='MLP probe, gain rule')
    ax.plot(mlp_value.cost_frac, mlp_value.task_acc, color='#6250d6', lw=2, label='MLP probe, cost-aware rule')
    ax.plot(length.cost_frac, length.task_acc, color='#eda100', lw=2, label='Length heuristic')
    ax.plot(rand.cost_frac, rand.task_acc, color='#8a8a85', lw=2, ls='--', label='Random')
    for name, marker, label in [('always_cheapest', 'o', 'Always 8B'), ('always_most_expensive', 's', 'Always 70B'),
                                ('oracle', '*', 'Oracle')]:
        p = base[name]
        ax.scatter(p['cost_frac'], p['task_acc'], marker=marker, s=200 if marker == '*' else 50,
                   color='#1f1f1e', edgecolor='white', lw=1.5, zorder=5, label=label)
    ax.set_xlabel('Total cost (fraction of always-70B)')
    ax.set_ylabel('Task accuracy')
    ax.set_title(f'MLP probe ({feature}): accuracy vs cost (test, n={n})', loc='left', fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'accuracy_vs_cost.png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'minilm')
