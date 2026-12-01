"""
Fine-tune a whole text encoder as the router (like Hybrid LLM), instead of a probe on frozen embeddings.

DeBERTa-v3-base reads each question and predicts P(8B correct) and P(70B correct), trained end to end with
the same loss as the probes and AdamW. We keep the epoch with the best val loss. Needs a GPU (~10 min on a
Colab A100).

Reads data/labels.csv, questions.csv, and splits.csv, writes results/finetuned/finetuned_deberta.csv.

    python router/finetune_encoder.py [model_id] [n_questions]   (the arguments are just for quick tests)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data'
OUT = BASE / 'results' / 'finetuned'
MODEL = 'microsoft/deberta-v3-base'
MODELS = ['llama-8b', 'llama-70b']
MAX_LEN, BATCH, EPOCHS, LR, SEED = 512, 32, 3, 2e-5, 0


def query_text(r):
    """
    The same text the probes embed (copied from common.py so this runs on Colab by itself).
    """
    if r.dataset != 'mmlupro':
        return r.question
    opts = '\n'.join(f'{"ABCDEFGHIJ"[i]}. {o}' for i, o in enumerate(json.loads(r.options)))
    return f'{r.question}\n\n{opts}'


class Router(nn.Module):
    """
    Encoder plus a linear head on the first token, one logit per model.
    """

    def __init__(self, name):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name, dtype=torch.float32)   # full-precision weights for training
        self.head = nn.Linear(self.enc.config.hidden_size, len(MODELS))

    def forward(self, **batch):
        return self.head(self.enc(**batch).last_hidden_state[:, 0])


def batches(enc, idx, Y=None, shuffle=False, rng=None):
    """
    Yield (inputs, labels) mini-batches from pre-tokenized inputs, padded per batch.
    """
    idx = rng.permutation(idx) if shuffle else idx
    for b in range(0, len(idx), BATCH):
        j = idx[b:b + BATCH]
        n = max(len(enc['input_ids'][i]) for i in j)
        pad = lambda key, v: torch.tensor([enc[key][i] + [v] * (n - len(enc[key][i])) for i in j])
        x = {'input_ids': pad('input_ids', 0), 'attention_mask': pad('attention_mask', 0)}
        yield x, (None if Y is None else torch.tensor(Y[j], dtype=torch.float32))


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else MODEL
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    labels = pd.read_csv(DATA / 'labels.csv').set_index('qid')
    if len(sys.argv) > 2:
        labels = labels.sample(int(sys.argv[2]), random_state=SEED)
    Q = pd.read_csv(DATA / 'questions.csv').set_index('qid')
    split = pd.read_csv(DATA / 'splits.csv').set_index('qid').split.loc[labels.index]
    df = labels.join(Q[['options']])
    texts = [query_text(r) for r in df.itertuples()]
    Y = df[MODELS].to_numpy(float)
    tr, va = (np.where(split.to_numpy() == s)[0] for s in ('train', 'val'))

    tok = AutoTokenizer.from_pretrained(name)
    enc = tok(texts, truncation=True, max_length=MAX_LEN)
    model = Router(name).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(tr) + BATCH - 1) // BATCH)
    sched = get_linear_schedule_with_warmup(opt, int(0.06 * steps), steps)
    bce = lambda logits, y: nn.functional.binary_cross_entropy_with_logits(logits, y, reduction='none').sum(1).mean()

    def predict(idx):
        model.eval()
        out = []
        with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
            for x, _ in batches(enc, idx):
                out.append(model(**{k: v.to(device) for k, v in x.items()}).float().cpu())
        return torch.cat(out)

    best, best_state = float('inf'), None
    for epoch in range(EPOCHS):
        model.train()
        for n, (x, y) in enumerate(batches(enc, tr, Y, shuffle=True, rng=rng)):
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == 'cuda'):
                logits = model(**{k: v.to(device) for k, v in x.items()})
            loss = bce(logits.float(), y.to(device))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if n % 100 == 0:
                print(f'epoch {epoch + 1} step {n} loss {loss.item():.4f}', flush=True)
        v = bce(predict(va), torch.tensor(Y[va], dtype=torch.float32)).item()
        print(f'epoch {epoch + 1}: validation loss {v:.4f}', flush=True)
        if v < best:
            best, best_state = v, {k: t.detach().clone() for k, t in model.state_dict().items()}

    model.load_state_dict(best_state)
    P = torch.sigmoid(predict(np.arange(len(df)))).numpy()
    out = pd.DataFrame({'qid': df.index, 'p_llama-8b': P[:, 0], 'p_llama-70b': P[:, 1]})
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / 'finetuned_deberta.csv', index=False)
    print('saved', out.shape, 'best validation loss', round(best, 4))


if __name__ == '__main__':
    main()
