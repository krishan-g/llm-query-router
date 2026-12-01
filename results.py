"""
Prints all the main results for the report (every table).

Every router is scored the same way on the 80/10/10 split: t is picked on val (cheapest within 3 points of
always-70B) and then used on test, and the router's own cost is added in. The routers are:

- MLP probes on MiniLM, BGE-large, and 8B hidden states (loaded from results/mlp/)
- linear probes on the same three, plus a kNN router (trained here)
- fine-tuned DeBERTa (predictions in results/finetuned/)
- the zero-shot prompted router (data/prompted.jsonl)
- a cascade that looks at the 8B's answer before deciding

Each one uses the threshold, gain, and (when it can) cost-aware rules. Table 10 uses the extra answers from
resample.py to look at label noise. The 8B hidden states (~560 MB) get downloaded from Hugging Face the 
first time.

    python results.py           print all tables
    python results.py --plot    also save results/figures/accuracy_vs_cost.png
"""
import json
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import KNeighborsClassifier

from router import common as cm, linear_probe as lp, mlp_probe as mp

warnings.filterwarnings('ignore')
pd.set_option('display.width', 170)
NAMES = {'minilm': 'MiniLM', 'bge': 'BGE-large', 'hidden': '8B hidden states'}
RULES = {'threshold': (cm.route, None), 'gain': (cm.route_gain, cm.GAIN_TS), 'cost-aware': (cm.route_value, cm.VALUE_TS)}
FINETUNED = 'finetuned_deberta.csv'


def header(title):
    print(f'\n{title}\n{"=" * len(title)}')


def standardize(X, tr):
    return (X - X[tr].mean(0)) / (X[tr].std(0) + 1e-6)


def bce(P, Y):
    P = np.clip(P, 1e-3, 1 - 1e-3)
    return -(Y * np.log(P) + (1 - Y) * np.log(1 - P)).sum(1).mean()


def linear_probs(Z, C, tr, va):
    """
    Train the linear probe the same way linear_probe.py does.
    """
    return lp.fit(Z, C, tr, va)[0]


def knn_probs(Z, C, tr, va):
    """
    kNN router: P(correct) is the share of the k nearest train questions the model
    got right. k is picked on val.
    """
    fits = [np.column_stack([KNeighborsClassifier(k, metric='cosine').fit(Z[tr], C[tr, j]).predict_proba(Z)[:, 1]
                             for j in range(2)]) for k in (10, 25, 50, 100, 200)]
    return min(fits, key=lambda P: bce(P[va], C[va]))


def finetuned_probs(df):
    """
    Predictions from the fine-tuned DeBERTa router.
    """
    P = pd.read_csv(cm.RESULTS / 'finetuned' / FINETUNED).set_index('qid')
    return P.loc[df.index, [f'p_{m}' for m in cm.MODELS]].to_numpy()


def layer_table(df, C, tr, va):
    """
    Val AUROC of a linear probe on each 8B layer (how we picked layer 24).
    """
    z = np.load(cm.FEATURE_DIR / cm.HIDDEN_FILE, allow_pickle=True)
    pos = pd.Series(np.arange(len(z['qid'])), index=z['qid']).loc[df.index].to_numpy()
    rows = {}
    for i, layer in enumerate(z['layers']):
        P = linear_probs(standardize(z['H'][pos, i].astype(np.float32), tr), C, tr, va)
        rows[f'layer {layer}'] = {'val AUROC 8B': roc_auc_score(C[va, 0], P[va, 0]),
                                  'val AUROC 70B': roc_auc_score(C[va, 1], P[va, 1])}
    return pd.DataFrame(rows).T


def summarize(curves, Ct, Kt):
    """
    Gap to the oracle curve and best accuracy under 40% cost, one row per curve.
    """
    return pd.DataFrame({k: {'gap to oracle curve': cm.oracle_gap(c, Ct, Kt),
                             'best acc at <=40% cost': c[c.cost_frac <= cm.TARGET_COST].task_acc.max()}
                         for k, c in curves.items()}).T


def main():
    df = cm.load()
    C = df[cm.MODELS].to_numpy(int)
    K = df[[f'cost_{m}' for m in cm.MODELS]].to_numpy(float)
    L = df[[f'latency_{m}' for m in cm.MODELS]].to_numpy(float)
    tr, va, te = ((df.split == s).to_numpy() for s in ('train', 'val', 'test'))
    Ct, Kt, Lt = C[te], K[te], L[te]
    n = len(Ct)
    print('LLM query router: core results (test split unless noted)')

    # routers: name -> (P per question, router cost per question, predicted extra cost or None)
    routers = {}
    for f in cm.FEATURES:
        X = cm.features(df, f)
        Z = standardize(X, tr)
        nets, mu, sd = mp.load_probe(f)
        rc = cm.router_cost(df, f)
        extra = cm.predicted_extra_cost(Z, K, tr)
        routers[f'MLP, {NAMES[f]}'] = (mp.predict(nets, (X - mu) / sd), rc, extra)
        routers[f'Linear, {NAMES[f]}'] = (linear_probs(Z, C, tr, va), rc, extra)
        if f == 'minilm':
            routers['kNN, MiniLM'] = (knn_probs(Z, C, tr, va), rc, None)
    routers['Fine-tuned DeBERTa'] = (finetuned_probs(df), np.zeros(len(df)), None)
    pr = pd.read_json(cm.DATA / 'prompted.jsonl', lines=True).set_index('qid').reindex(df.index)
    routers['Prompted 8B (zero-shot)'] = (pr[[f'p_{m}' for m in cm.MODELS]].to_numpy(),
                                          pr['router_cost'].fillna(0).to_numpy(), None)

    def inputs(name, rule):
        """
        Cost-aware rule also needs the predicted extra cost as a third column.
        """
        P, rc, extra = routers[name]
        return np.column_stack([P, extra]) if rule == 'cost-aware' else P

    # 1. Data and baselines
    header('Table 1. Data split and baselines')
    print(f"Questions: {len(df):,} ({(df.dataset == 'math').sum():,} MATH, {(df.dataset == 'mmlupro').sum():,} MMLU-Pro); "
          f"train / val / test = {tr.sum():,} / {va.sum():,} / {te.sum():,}\n")
    base = {'Always 8B': cm.metrics(np.zeros(n, int), Ct, Kt, Lt),
            'Always 70B': cm.metrics(np.ones(n, int), Ct, Kt, Lt),
            'Oracle': cm.metrics(cm.oracle_choice(Ct), Ct, Kt, Lt)}
    t1 = pd.DataFrame(base).T[['task_acc', 'cost_frac', 'frac_llama-70b', 'latency_s']]
    t1.columns = ['accuracy', 'cost (frac of 70B)', 'sent to 70B', 'latency (s)']
    print(t1.round(3).to_string())
    acc70 = base['Always 70B']['task_acc']
    groups = pd.Series(np.select([Ct.all(1), Ct[:, 0] > Ct[:, 1], Ct[:, 1] > Ct[:, 0]],
                                 ['both solve', 'only 8B solves', 'only 70B solves'], 'neither solves'))
    print('\nQuestion groups:', ', '.join(f'{g} {v:.1%}' for g, v in groups.value_counts(normalize=True).items()))

    # 2. Layer choice for hidden states (on validation)
    header('Table 2. Choosing the 8B layer (linear probe, validation AUROC)')
    print(layer_table(df, C, tr, va).round(3).to_string())
    print(f'Layer used: {cm.HIDDEN_LAYER}')

    # 3. Prediction quality
    header('Table 3. How well each router predicts correctness (test AUROC)')
    only70 = (Ct[:, 0] == 0) & (Ct[:, 1] == 1)
    subj = df[tr].groupby(['dataset', 'subject'])[cm.MODELS].mean()
    P_subj = subj.loc[list(zip(df.dataset[te], df.subject[te]))].to_numpy()
    rows = {}
    for name, P in [(k, v[0][te]) for k, v in routers.items()] + [('Subject only (baseline)', P_subj)]:
        rows[name] = {'8B head': roc_auc_score(Ct[:, 0], P[:, 0]), '70B head': roc_auc_score(Ct[:, 1], P[:, 1]),
                      'only-70B (gain)': roc_auc_score(only70, P[:, 1] - P[:, 0])}
    print(pd.DataFrame(rows).T.round(3).to_string())

    # 4. Curves: gap to oracle and best accuracy under the cost target
    header('Table 4. Accuracy-vs-cost curves (test)')
    rand = pd.concat([cm.sweep(np.random.default_rng(s).uniform(size=(n, 2)), Ct, Kt, Lt)
                      for s in range(20)]).groupby('t', as_index=False).mean()
    train_len = np.sort(df.text[tr].str.len().to_numpy())
    pct = np.searchsorted(train_len, df.text[te].str.len().to_numpy(), side='right') / (len(train_len) + 1)
    length = cm.sweep(np.stack([1 - pct, np.ones(n)], 1), Ct, Kt, Lt)
    curves = {}
    for name, (P, rc, extra) in routers.items():
        for rule, (fn, ts) in RULES.items():
            if rule == 'cost-aware' and extra is None:
                continue
            curves[f'{name}, {rule}'] = cm.sweep(inputs(name, rule)[te], Ct, Kt, Lt, rule=fn, ts=ts, router_cost=rc[te])
    # Cost only: cost-aware rule with the same predicted gain for every question, so it just sends the
    # cheapest questions to the 70B first. Shows how much comes from predicting cost alone
    extra = routers[f"MLP, {NAMES['minilm']}"][2]
    flat = np.column_stack([np.zeros(len(df)), np.full(len(df), 0.3), extra])
    curves['Cost only (predicted 70B extra cost, MiniLM)'] = cm.sweep(flat[te], Ct, Kt, Lt, rule=cm.route_value,
                                                                     ts=cm.VALUE_TS)
    curves['Length heuristic'], curves['Random'] = length, rand
    print(summarize(curves, Ct, Kt).round(3).to_string())
    print('(gap to oracle curve: average accuracy below the oracle across the cost range, lower is better)')

    # 5. Operating points chosen on validation
    header('Table 5. Operating points (t chosen on validation, applied to test)')
    acc70_val = C[va, 1].mean()
    rows, chosen = {}, {}
    for name, (P, rc, extra) in routers.items():
        for rule, (fn, ts) in RULES.items():
            if rule == 'cost-aware' and extra is None:
                continue
            Pin = inputs(name, rule)
            t = cm.pick_t(cm.sweep(Pin[va], C[va], K[va], L[va], rule=fn, ts=ts, router_cost=rc[va]), acc70_val)
            ch = fn(Pin[te], t)
            m = cm.metrics(ch, Ct, Kt, Lt, router_cost=rc[te])
            gap = 100 * (acc70 - m['task_acc'])
            rows[f'{name}, {rule}'] = {'t*': t, 'accuracy': m['task_acc'], 'gap to 70B (pts)': gap,
                                       'cost': m['cost_frac'], 'sent to 70B': m['frac_llama-70b'],
                                       'routing acc': m['routing_acc'],
                                       'meets target': gap <= cm.TARGET_GAP and m['cost_frac'] <= cm.TARGET_COST}
            chosen[f'{name}, {rule}'] = ch
    print(pd.DataFrame(rows).T.to_string(formatters={'t*': '{:.2f}'.format, 'accuracy': '{:.3f}'.format,
                                                     'gap to 70B (pts)': '{:.1f}'.format, 'cost': '{:.3f}'.format,
                                                     'sent to 70B': '{:.3f}'.format, 'routing acc': '{:.3f}'.format}))

    # 6. Cascade: the 8B always answers, and its answer decides whether to escalate
    header('Table 6. Cascade: escalate to the 70B after seeing the 8B answer (test)')
    j = pd.read_json(cm.DATA / 'llama-8b.jsonl', lines=True).set_index('qid').loc[df.index]
    F = np.column_stack([np.log1p(j.out_tok), j.truncated, j.pred.isna(), df.dataset == 'math',
                         np.log1p(j.in_tok)]).astype(float)
    p_ok = LogisticRegression(max_iter=1000).fit(F[tr], C[tr, 0]).predict_proba(F)[:, 1]
    Kc = K.copy()
    Kc[:, 1] += K[:, 0]   # escalating pays for both answers
    scale = Kc[te, 1].sum() / Kt[:, 1].sum()   # keep cost as a fraction of plain always-70B
    cascade = cm.sweep(np.column_stack([p_ok, np.ones(len(df))])[te], Ct, Kc[te], Lt)
    cascade['cost_frac'] *= scale
    simple = (j.truncated | j.pred.isna()).to_numpy()[te].astype(int)
    m = cm.metrics(simple, Ct, Kc[te], Lt)
    print(f'AUROC of P(8B answer is right) from answer features: {roc_auc_score(Ct[:, 0], p_ok[te]):.3f}')
    print(f"Rule 'escalate if the 8B answer is cut off or has no final answer': accuracy {m['task_acc']:.3f}, "
          f"cost {m['cost_frac'] * scale:.3f}, escalated {simple.mean():.3f}")
    print(summarize({'Cascade (learned from answer features)': cascade, 'Random': rand}, Ct, Kt).round(3).to_string())
    curves['Cascade (8B answer features)'] = cascade

    # 7. Router cost accounting for the hidden-state router
    header('Table 7. Hidden-state router (MLP, gain rule) under different router-cost accounting')
    P, rc, _ = routers[f"MLP, {NAMES['hidden']}"]
    K2 = Kt.copy()
    K2[:, 1] += rc[te]   # 8B pass wasted only when the question goes to the 70B
    reuse = cm.sweep(P[te], Ct, K2, Lt, rule=cm.route_gain, ts=cm.GAIN_TS)
    reuse['cost_frac'] *= K2[:, 1].sum() / Kt[:, 1].sum()
    variants = {'not charged': cm.sweep(P[te], Ct, Kt, Lt, rule=cm.route_gain, ts=cm.GAIN_TS),
                'charged only when sent to 70B (8B pass reused)': reuse,
                'charged on every question (main results)': curves[f"MLP, {NAMES['hidden']}, gain"]}
    print(f'8B pass costs {rc[te].sum() / Kt[:, 1].sum():.1%} of always-70B')
    print(summarize(variants, Ct, Kt).round(3).to_string())

    # 8. Failure analysis for the hidden-state MLP router
    header('Table 8. Failure analysis: outcomes at the operating point (hidden-state MLP)')
    orc = cm.oracle_choice(Ct)
    rows = {}
    for rule in RULES:
        ch = chosen[f"MLP, {NAMES['hidden']}, {rule}"]
        out = pd.Series(np.select([~Ct.any(1), ch == orc, ch < orc],
                                  ['no model solves', 'optimal', 'under-routed'], 'over-routed'))
        rows[f'{rule} rule'] = out.value_counts(normalize=True)
        rows[f'{rule} rule']['no-solve sent to 70B'] = ((ch == 1) & ~Ct.any(1)).mean()
    print(pd.DataFrame(rows).T.round(3).to_string())

    header('Table 9. Average predictions by true group (test)')
    rows = {}
    for name in (f"MLP, {NAMES['minilm']}", f"MLP, {NAMES['hidden']}"):
        P = routers[name][0][te]
        t = pd.DataFrame({'P(8B)': P[:, 0], 'P(70B)': P[:, 1], 'gain': P[:, 1] - P[:, 0], 'group': groups})
        rows[name] = t.groupby('group').mean()
    order = ['both solve', 'only 8B solves', 'only 70B solves', 'neither solves']
    print(pd.concat(rows, axis=1).loc[order].round(3).to_string())

    # 10. Label noise from the 3 extra answers (resample.py)
    header('Table 10. Label noise: 3 extra answers per question at temperature 0.7 (test)')
    path = cm.DATA / 'samples.csv'
    if not path.exists():
        print('data/samples.csv not found (run python -m router.resample, then python -m router.resample --slim); skipped')
    else:
        S = pd.read_csv(path)
        att = S.pivot_table(index='qid', columns=['model', 'sample'], values='correct').reindex(df.index[te])
        rows = {}
        for j, m in enumerate(cm.MODELS):
            a = np.column_stack([Ct[:, j], att[m].to_numpy()])   # original label + 3 extra attempts
            rows[m] = {'original accuracy': a[:, 0].mean(), 'extra-attempt accuracy': a[:, 1:].mean(),
                       'attempts disagree (share of questions)': ((a.min(1) == 0) & (a.max(1) == 1)).mean(),
                       'extra attempt differs from original label': (a[:, 1:] != a[:, :1]).mean()}
        print(pd.DataFrame(rows).T.round(3).to_string())
        P_rate = np.column_stack([att[m].mean(1).to_numpy() for m in cm.MODELS])
        print(f"\n'Only 70B solves' questions where the 8B is right in at least 1 of 3 extra attempts: "
              f"{(att['llama-8b'].max(1).to_numpy()[only70] == 1).mean():.1%}")
        ceiling = cm.sweep(P_rate, Ct, Kt, Lt, rule=cm.route_gain, ts=cm.GAIN_TS)
        print('\nCeiling: a router that knows each question\'s success rate (from the 3 extra attempts), gain rule')
        rows = {'success-rate router (ceiling)': {
                    'AUROC 8B': roc_auc_score(Ct[:, 0], P_rate[:, 0]), 'AUROC 70B': roc_auc_score(Ct[:, 1], P_rate[:, 1]),
                    'AUROC only-70B': roc_auc_score(only70, P_rate[:, 1] - P_rate[:, 0]),
                    'gap to oracle curve': cm.oracle_gap(ceiling, Ct, Kt),
                    'best acc at <=40% cost': ceiling[ceiling.cost_frac <= cm.TARGET_COST].task_acc.max()}}
        P = routers[f"MLP, {NAMES['hidden']}"][0][te]
        best = curves[f"MLP, {NAMES['hidden']}, gain"]
        rows['MLP, 8B hidden states (gain rule)'] = {
            'AUROC 8B': roc_auc_score(Ct[:, 0], P[:, 0]), 'AUROC 70B': roc_auc_score(Ct[:, 1], P[:, 1]),
            'AUROC only-70B': roc_auc_score(only70, P[:, 1] - P[:, 0]), 'gap to oracle curve': cm.oracle_gap(best, Ct, Kt),
            'best acc at <=40% cost': best[best.cost_frac <= cm.TARGET_COST].task_acc.max()}

        # same probe but trained on soft labels (share of the 4 tries each model got right)
        rate = S.pivot_table(index='qid', columns='model', values='correct').reindex(df.index)[cm.MODELS].to_numpy()
        soft = (C + 3 * rate) / 4
        X = cm.features(df, 'hidden')
        _, mu, sd = mp.load_probe('hidden')
        Z = (X - mu) / sd
        hp = json.loads((mp.OUT / 'hidden' / 'summary.json').read_text())['hyperparameters']
        P = mp.predict([mp.train(Z[tr], soft[tr], Z[va], soft[va], seed=s, **hp)[0] for s in mp.SEEDS], Z)[te]
        c = cm.sweep(P, Ct, Kt, Lt, rule=cm.route_gain, ts=cm.GAIN_TS, router_cost=routers[f"MLP, {NAMES['hidden']}"][1][te])
        rows['MLP, 8B hidden states, soft labels (gain rule)'] = {
            'AUROC 8B': roc_auc_score(Ct[:, 0], P[:, 0]), 'AUROC 70B': roc_auc_score(Ct[:, 1], P[:, 1]),
            'AUROC only-70B': roc_auc_score(only70, P[:, 1] - P[:, 0]), 'gap to oracle curve': cm.oracle_gap(c, Ct, Kt),
            'best acc at <=40% cost': c[c.cost_frac <= cm.TARGET_COST].task_acc.max()}
        print(pd.DataFrame(rows).T.round(3).to_string())

    if '--plot' in sys.argv:
        plot(curves, base, n)


def plot(curves, base, n):
    """
    Save the main accuracy-vs-cost figure for the report.
    """
    import matplotlib.pyplot as plt
    out = cm.RESULTS / 'figures'
    out.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 5.2), dpi=150)
    ax.grid(True, color='#e6e5e0')
    ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    show = [(f"MLP, {NAMES['hidden']}, cost-aware", '#eb6834', '-'), (f"MLP, {NAMES['hidden']}, gain", '#eb6834', ':'),
            (f"MLP, {NAMES['minilm']}, gain", '#2a78d6', '-'), ('Fine-tuned DeBERTa, gain', '#6250d6', '-'),
            ('Prompted 8B (zero-shot), gain', '#1baf7a', '-'),
            ('Cost only (predicted 70B extra cost, MiniLM)', '#1f1f1e', ':'), ('Length heuristic', '#eda100', '-'),
            ('Random', '#8a8a85', '--')]
    for name, color, ls in show:
        if name in curves:
            c = curves[name]
            ax.plot(c.cost_frac, c.task_acc, color=color, lw=2, ls=ls, label=name)
    for name, marker in (('Always 8B', 'o'), ('Always 70B', 's'), ('Oracle', '*')):
        ax.scatter(base[name]['cost_frac'], base[name]['task_acc'], marker=marker, s=200 if marker == '*' else 50,
                   color='#1f1f1e', edgecolor='white', lw=1.5, zorder=5, label=name)
    ax.set_xlabel('Total cost (fraction of always-70B)')
    ax.set_ylabel('Task accuracy')
    ax.set_title(f'Accuracy vs cost (test, n={n:,})', loc='left', fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc='lower right')
    fig.tight_layout()
    fig.savefig(out / 'accuracy_vs_cost.png')
    print(f'\nSaved {out / "accuracy_vs_cost.png"}')


if __name__ == '__main__':
    main()
