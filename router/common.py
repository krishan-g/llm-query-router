"""
Shared code that every router uses: file paths, loading the data, the train/val/test split, the question
representations, the three routing rules, and the functions that score a router.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# Paths
BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data'              # questions, labels, split, model answers
FEATURE_DIR = BASE / 'features'   # cached question representations
RESULTS = BASE / 'results'        # router outputs

# Settings
SEED = 0
SPLIT = {'train': 0.8, 'val': 0.1, 'test': 0.1}
EMBED_MODEL = 'sentence-transformers/all-MiniLM-L6-v2'
# Frozen sentence encoders to compare
ENCODERS = {'minilm': (EMBED_MODEL, 'embeddings_minilm.npz'),
            'bge': ('BAAI/bge-large-en-v1.5', 'embeddings_bge.npz')}
# 8B hidden states (made by extract_hidden.py), kept on Hugging Face since the file is ~560 MB
HIDDEN_REPO, HIDDEN_FILE, HIDDEN_LAYER = 'krishan-g/llm-router-hidden-states', 'hidden_llama8b.npz', 24   # layer 24 did best on val
# representations the probes can be trained on
FEATURES = ['minilm', 'bge', 'hidden']
PRICE_8B_INPUT = 0.02   # 8B input price on DeepInfra ($ per 1M tokens)

MODELS = ['llama-8b', 'llama-70b'] # cheapest to most expensive
TARGET_GAP, TARGET_COST = 3.0, 0.40
STEP = 0.01


# Data
def load():
    """
    Build the per-question table: joins the pilot's correctness bits and costs with the
    MMLU-Pro answer options, text to embed, question splits, and response latencies.
    """
    labels = pd.read_csv(DATA / 'labels.csv').set_index('qid')
    Q = pd.read_csv(DATA / 'questions.csv').set_index('qid')
    df = labels.join(Q[['options']])
    df['text'] = [query_text(r) for r in df.itertuples()]
    return df.join(splits(df)).join(latencies())


def query_text(r):
    """
    Return text to embed for one question (MMLU-Pro questions include answer options).
    """
    if r.dataset != 'mmlupro':
        return r.question
    opts = '\n'.join(f'{"ABCDEFGHIJ"[i]}. {o}' for i, o in enumerate(json.loads(r.options)))
    return f'{r.question}\n\n{opts}'


def splits(df):
    """
    Return each question's split (train / val / test), stratified by dataset, and save it to data/splits.csv.

    We first rebuild the old 60/20/20 split, then move half of the old val + test questions into train and
    split the rest evenly into val and test. That way the prompted router (only run on the old val + test
    questions) still covers every new val and test question.
    """
    rng = np.random.default_rng(SEED)
    old = []
    for _, g in df.groupby('dataset'):
        n = len(g)
        n_train, n_val = round(n * 0.6), round(n * 0.2)
        names = ['train'] * n_train + ['val'] * n_val + ['test'] * (n - n_train - n_val)
        old += list(zip(g.index[rng.permutation(n)], names))
    old = pd.DataFrame(old, columns=['qid', 'split']).set_index('qid').split

    rng = np.random.default_rng(SEED)
    split = old.copy()
    for _, g in df.groupby('dataset'):
        n = len(g)
        n_val = round(n * SPLIT['val'])
        n_test = n - round(n * SPLIT['train']) - n_val
        pool = old.loc[g.index][lambda s: s != 'train'].index
        pool = pool[rng.permutation(len(pool))]
        split[pool] = 'train'
        split[pool[:n_val]] = 'val'
        split[pool[n_val:n_val + n_test]] = 'test'
    split.to_frame().reset_index().to_csv(DATA / 'splits.csv', index=False)
    return split.to_frame()


def latencies():
    """
    Return each model's response time per question.
    """
    lat = pd.concat([pd.read_json(DATA / f'{m}.jsonl', lines=True).set_index('qid')['latency'].rename(f'latency_{m}')
                     for m in MODELS], axis=1)
    return lat


def embeddings(df, encoder='minilm'):
    """
    Return one embedding per question from a frozen encoder (384 numbers for MiniLM, 1024 for BGE).
    Embeddings are cached in features/.
    """
    name, file = ENCODERS[encoder]
    path = FEATURE_DIR / file
    if path.exists():
        z = np.load(path, allow_pickle=True)
        cached = dict(zip(z['qid'], z['X']))
        if set(df.index) <= set(cached):
            return np.stack([cached[q] for q in df.index])
    from sentence_transformers import SentenceTransformer
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    X = SentenceTransformer(name, device=device).encode(df['text'].tolist(), batch_size=32,
                                                        normalize_embeddings=True, show_progress_bar=True)
    np.savez(path, qid=df.index.to_numpy(dtype=object), X=X)
    return X


def hidden_states(df, layer=HIDDEN_LAYER):
    """
    Return the 8B's hidden state at the last prompt token for one layer (4096 numbers per question).
    Downloads the file from Hugging Face the first time.
    """
    path = FEATURE_DIR / HIDDEN_FILE
    if not path.exists():
        from huggingface_hub import hf_hub_download
        hf_hub_download(HIDDEN_REPO, HIDDEN_FILE, repo_type='dataset', local_dir=FEATURE_DIR)
    z = np.load(path, allow_pickle=True)
    pos = pd.Series(np.arange(len(z['qid'])), index=z['qid']).loc[df.index].to_numpy()
    return z['H'][pos, list(z['layers']).index(layer)].astype(np.float32)


def features(df, feature):
    """
    Return the representation for feature: 'minilm', 'bge', or 'hidden'.
    """
    return hidden_states(df) if feature == 'hidden' else embeddings(df, feature)


def router_cost(df, feature):
    """
    Return what it costs to get each question's representation. The sentence encoders run locally so
    they're free, but hidden states need an 8B pass over the prompt, so we charge the 8B's input tokens.
    """
    if feature != 'hidden':
        return np.zeros(len(df))
    tokens = pd.read_json(DATA / 'llama-8b.jsonl', lines=True).set_index('qid')['in_tok']
    return tokens.loc[df.index].to_numpy() * PRICE_8B_INPUT / 1e6


def embed_latency(texts, encoder='minilm'):
    """
    Return the average time to embed one text on the CPU.
    """
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer(ENCODERS[encoder][0], device='cpu')
    enc.encode(texts[:2])
    t0 = time.perf_counter()
    for t in texts:
        enc.encode([t])
    return (time.perf_counter() - t0) / len(texts)


# Routing rules and metrics
def route(P, t):
    """
    First routing rule: send each question to the cheapest model whose predicted
    P(correct) exceeds t, otherwise to the most expensive model if none does.
    """
    k = P.shape[1]
    above = (P[:, :k - 1] > t) | (t <= 0)
    return np.where(above.any(1), above.argmax(1), k - 1)


def route_gain(P, t):
    """
    Second routing rule (gain rule): send a question to the expensive model only when it is
    predicted to beat the cheap model by more than t, so P(expensive) - P(cheap) > t.
    """
    gain = P[:, 1] - P[:, 0]
    return ((gain > t) | (t <= -1)).astype(int)


GAIN_TS = np.round(np.arange(-1, 1 + STEP / 2, STEP), 6)


def route_value(P, t):
    """
    Third routing rule (cost-aware): send a question to the expensive model when the predicted gain per
    extra dollar is above t. The third column of P is the 70B's predicted extra cost (from
    predicted_extra_cost), scaled so its average is 1.
    """
    value = (P[:, 1] - P[:, 0]) / P[:, 2]
    return ((value > t) | (t <= VALUE_TS[0])).astype(int)


VALUE_TS = np.round(np.arange(-3, 6 + STEP / 2, STEP), 6)


def predicted_extra_cost(Z, K, train):
    """
    Predict how much more the 70B's answer will cost than the 8B's, using only the question's
    representation. Fits a ridge regression on log cost for each model on the train split, then scales
    the result so the train average is 1.
    """
    from sklearn.linear_model import Ridge
    pred = np.column_stack([np.exp(Ridge(alpha=100).fit(Z[train], np.log(K[train, j])).predict(Z))
                            for j in range(K.shape[1])])
    extra = np.maximum(pred[:, -1] - pred[:, 0], 1e-7)
    return extra / extra[train].mean()


def oracle_choice(C):
    """
    Perfect router given the true correctness bits C. Routes to cheapest model that
    answers correctly, or the cheapest model when no model answers correctly.
    """
    return np.where(C.any(1), C.argmax(1), 0)


def metrics(choice, C, K, L, router_latency=0.0, router_cost=0.0):
    """
    Score one routing decision per question. The router's own cost gets added to the total cost.
    """
    idx = np.arange(len(C))
    orc = oracle_choice(C)
    any_ok = C.any(1)
    out = {
        'task_acc': C[idx, choice].mean(),
        'cost_frac': (K[idx, choice].sum() + np.broadcast_to(router_cost, len(C)).sum()) / K[:, -1].sum(),
        'routing_acc': (choice == orc).mean(),
        'latency_s': (L[idx, choice] + router_latency).mean(),
        'under_routed': ((choice < orc) & any_ok).mean(),
        'over_routed': ((choice > orc) & any_ok).mean(),
        'none_solve_sent_expensive': ((choice > 0) & ~any_ok).mean(),
    }
    for j, m in enumerate(MODELS):
        out[f'frac_{m}'] = (choice == j).mean()
    return out


def sweep(P, C, K, L, router_latency=0.0, rule=route, ts=None, router_cost=0.0):
    """
    Apply routing rule at every threshold in ts to get router's accuracy-vs-cost curve.
    """
    if ts is None:
        ts = np.round(np.arange(0, 1 + STEP / 2, STEP), 6)
    return pd.DataFrame([{'t': t, **metrics(rule(P, t), C, K, L, router_latency, router_cost)} for t in ts])


def pick_t(curve, acc_ref):
    """
    Return the cheapest threshold on a curve whose accuracy is within TARGET_GAP points of acc_ref.
    """
    ok = curve[curve.task_acc >= acc_ref - TARGET_GAP / 100 - 1e-12]
    return None if ok.empty else float(ok.sort_values(['cost_frac', 't']).iloc[0].t)


def oracle_gap(curve, C, K):
    """
    Average accuracy shortfall of a router's curve below the oracle curve.
    """
    L0 = np.zeros_like(K)
    orc = metrics(oracle_choice(C), C, K, L0)
    cheap = metrics(np.zeros(len(C), int), C, K, L0)
    xs = np.linspace(cheap['cost_frac'], 1.0, 401)
    best = np.interp(xs, [cheap['cost_frac'], orc['cost_frac'], 1.0],
                     [cheap['task_acc'], orc['task_acc'], max(orc['task_acc'], C[:, -1].mean())])
    c = curve.sort_values('cost_frac')
    router = np.array([c.task_acc[c.cost_frac <= x + 1e-12].max() if (c.cost_frac <= x + 1e-12).any()
                       else cheap['task_acc'] for x in xs])
    return float(np.mean(best - router))
