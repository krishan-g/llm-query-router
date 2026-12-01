"""
Inference demo: route one question with the trained routers.

    python predict.py "What is the derivative of x^3?"   route a new question (MiniLM probe)
    python predict.py --qid mmlupro_123                  route a dataset question with every router
                                                         and show what each model actually did
    python predict.py                                    route a random test question

For each router it prints P(8B correct), P(70B correct), and what each routing rule picks (using the t
picked on val, same as results.py). The hidden-state probe and DeBERTa need precomputed inputs, so new
text only goes through the MiniLM probe.
"""
import sys
import warnings

import numpy as np
import pandas as pd

from router import common as cm, mlp_probe as mp

warnings.filterwarnings('ignore')
RULES = {'threshold': (cm.route, None), 'gain': (cm.route_gain, cm.GAIN_TS), 'cost-aware': (cm.route_value, cm.VALUE_TS)}


def encode(text):
    """
    Embed new text with MiniLM (same settings as training).
    """
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(cm.EMBED_MODEL, device='cpu').encode([text], normalize_embeddings=True)


def inputs(P, extra, rule):
    """
    Cost-aware rule also needs the predicted extra cost as a third column.
    """
    return np.column_stack([P, extra]) if rule == 'cost-aware' else P


def thresholds(P, extra, rc, df, C, K, L):
    """
    t for each rule, picked on val (cheapest within 3 points of always-70B).
    """
    va = (df.split == 'val').to_numpy()
    acc70 = C[va, 1].mean()
    return {rule: cm.pick_t(cm.sweep(inputs(P, extra, rule)[va], C[va], K[va], L[va], rule=fn, ts=ts,
                                     router_cost=rc[va]), acc70)
            for rule, (fn, ts) in RULES.items() if rule != 'cost-aware' or extra is not None}


def main():
    df = cm.load()
    C = df[cm.MODELS].to_numpy(int)
    K = df[[f'cost_{m}' for m in cm.MODELS]].to_numpy(float)
    L = df[[f'latency_{m}' for m in cm.MODELS]].to_numpy(float)
    tr = (df.split == 'train').to_numpy()
    args = sys.argv[1:]
    qid = None
    if args[:1] == ['--qid']:
        if len(args) < 2 or args[1] not in df.index:
            sys.exit('usage: python predict.py --qid <question id>, e.g. math_100 or mmlupro_123 (see data/labels.csv)')
        qid = args[1]
    if not args:
        test = df.index[df.split == 'test']
        qid = test[np.random.default_rng().integers(len(test))]
    text = df.text[qid] if qid else ' '.join(args)
    i = df.index.get_loc(qid) if qid else len(df)   # a new question goes in an extra last row

    print(f'Question{f" ({qid}, {df.dataset[qid]}, {df.split[qid]} split)" if qid else ""}:\n')
    print(text[:600] + ('...' if len(text) > 600 else ''), '\n')

    rows = {}
    for feature, name in (('hidden', 'MLP, 8B hidden states (best)'), ('minilm', 'MLP, MiniLM')):
        if qid is None and feature == 'hidden':
            continue
        X = cm.features(df, feature)
        if qid is None:
            X = np.vstack([X, encode(text)])
        nets, mu, sd = mp.load_probe(feature)
        P = mp.predict(nets, (X - mu) / sd)
        Z = (X - X[:len(df)][tr].mean(0)) / (X[:len(df)][tr].std(0) + 1e-6)
        n_extra = len(X) - len(df)
        extra = cm.predicted_extra_cost(Z, np.vstack([K, np.ones((n_extra, 2))]), np.r_[tr, np.zeros(n_extra, bool)])
        rc = cm.router_cost(df, feature)
        ts = thresholds(P[:len(df)], extra[:len(df)], rc, df, C, K, L)
        rows[name] = (P[i], {rule: cm.MODELS[int(fn(inputs(P, extra, rule)[i:i + 1], ts[rule])[0])]
                             for rule, (fn, _) in RULES.items()}, extra[i])
    if qid:
        P = pd.read_csv(cm.RESULTS / 'finetuned' / 'finetuned_deberta.csv').set_index('qid').loc[df.index].to_numpy()
        ts = thresholds(P, None, np.zeros(len(df)), df, C, K, L)
        rows['Fine-tuned DeBERTa'] = (P[i], {rule: cm.MODELS[int(RULES[rule][0](P[i:i + 1], ts[rule])[0])]
                                             for rule in ('threshold', 'gain')}, None)

    print(f"{'router':30s} {'P(8B ok)':>8s} {'P(70B ok)':>9s}   threshold   gain        cost-aware")
    for name, (p, decisions, extra) in rows.items():
        cost_note = f'  (70B answer predicted {extra:.1f}x the average extra cost)' if extra is not None else ''
        print(f"{name:30s} {p[0]:8.2f} {p[1]:9.2f}   {decisions['threshold']:11s} {decisions['gain']:11s} "
              f"{decisions.get('cost-aware', '-'):11s}{cost_note}")
    if qid is None:
        print('\n(new text: the hidden-state probe and DeBERTa need precomputed inputs; use --qid for a dataset question)')
    else:
        r = df.loc[qid]
        best = 'llama-8b' if r['llama-8b'] else 'llama-70b' if r['llama-70b'] else 'llama-8b (neither solves it)'
        print(f"\nActual: 8B {'right' if r['llama-8b'] else 'wrong'}, 70B {'right' if r['llama-70b'] else 'wrong'}  "
              f"->  oracle sends it to {best}")


if __name__ == '__main__':
    main()
