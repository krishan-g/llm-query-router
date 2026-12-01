"""
Get 3 more answers per question from both models, to see how noisy our labels are.

The pilot only asked each model once (temperature 0), so every label is a single try. Here we ask each
model 3 more times at temperature 0.7 with the same prompt and grading. That tells us how often a model
flips between right and wrong, and gives a soft label (fraction of tries correct) we can train on.

Goes through test, then val, then train, and picks up where it left off if stopped. Needs the DeepInfra key:

    DEEPINFRA_API_KEY=... python -m router.resample
    python -m router.resample --slim    write data/samples.csv (no answer text, small enough for GitHub)
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from openai import OpenAI

from .pilot import MAX_TOKENS, MODELS, ROOT, grade, load_questions, prompt

N_SAMPLES = 3
TEMPERATURE = 0.7
MAX_WORKERS = 160   # more than this gets rate limited
BUDGET = 11.50   # stop once we've spent this much ($)


def ask(client, key, r, k):
    """
    One sampled answer, priced like the pilot. Returns None if the request fails (it gets retried next run).
    """
    mid, pin, pout = MODELS[key]
    try:
        resp = client.chat.completions.create(model=mid, messages=[{'role': 'user', 'content': prompt(r)}],
                                              temperature=TEMPERATURE, max_tokens=MAX_TOKENS, seed=k)
    except Exception as e:
        print(f'failed {key} {r.name} #{k}: {type(e).__name__}', flush=True)
        return None
    u, text = resp.usage, resp.choices[0].message.content or ''
    return {'qid': r.name, 'model': key, 'sample': k, 'response': text, 'out_tok': u.completion_tokens,
            'cost': getattr(u, 'estimated_cost', None) or (u.prompt_tokens * pin + u.completion_tokens * pout) / 1e6,
            'truncated': resp.choices[0].finish_reason == 'length'}


def main():
    Q = load_questions()
    split = pd.read_csv(ROOT / 'splits.csv').set_index('qid').split
    order = [q for s in ('test', 'val', 'train') for q in split.index[split == s]]
    client = OpenAI(api_key=os.environ['DEEPINFRA_API_KEY'], base_url='https://api.deepinfra.com/v1/openai',
                    max_retries=5)
    done, spent = {}, 0.0
    for key in MODELS:
        path = ROOT / f'samples_{key}.jsonl'
        done[key] = set()
        if path.exists():
            with open(path) as f:
                for r in map(json.loads, f):
                    done[key].add((r['qid'], r['sample']))
                    spent += r['cost']
    print(f'already spent ${spent:.2f} of ${BUDGET:.2f}', flush=True)

    # alternate models per question so both cover the same questions if we hit the budget
    todo = [(key, q, k) for q in order for key in MODELS for k in range(1, N_SAMPLES + 1)
            if (q, k) not in done[key]]
    print(f'{len(todo)} answers to go', flush=True)
    files = {key: open(ROOT / f'samples_{key}.jsonl', 'a') for key in MODELS}
    t0 = time.time()
    with ThreadPoolExecutor(MAX_WORKERS) as ex:
        futures = [ex.submit(ask, client, key, Q.loc[q], k) for key, q, k in todo]
        for n, fut in enumerate(as_completed(futures), 1):
            rec = fut.result()
            if rec is None:
                continue
            # grade here on the main thread (math_verify's timeout uses signals)
            rec['pred'], rec['truth'], rec['correct'] = grade(Q.loc[rec['qid']], rec['response'])
            files[rec['model']].write(json.dumps(rec) + '\n')
            files[rec['model']].flush()
            spent += rec['cost']
            if n % 1000 == 0:
                print(f'{n}/{len(todo)}  spent ${spent:.2f}  ({(time.time() - t0) / n * (len(todo) - n) / 60:.0f} min left)',
                      flush=True)
            if spent >= BUDGET:
                print(f'budget reached (${spent:.2f}), stopping', flush=True)
                ex.shutdown(wait=False, cancel_futures=True)
                break
    for f in files.values():
        f.close()
    print('done', flush=True)


def write_slim():
    """
    Write data/samples.csv (everything but the answer text, since the full files are too big for GitHub).
    """
    cols = ['qid', 'model', 'sample', 'correct', 'cost', 'out_tok', 'truncated']
    if not all((ROOT / f'samples_{key}.jsonl').exists() for key in MODELS):
        sys.exit('data/samples_<model>.jsonl not found: run python -m router.resample first (needs DEEPINFRA_API_KEY). '
                 'data/samples.csv is already in the repo.')
    S = pd.concat([pd.read_json(ROOT / f'samples_{key}.jsonl', lines=True)[cols] for key in MODELS])
    S.sort_values(['qid', 'model', 'sample']).to_csv(ROOT / 'samples.csv', index=False)
    print(f'wrote data/samples.csv ({len(S)} answers)')


if __name__ == '__main__':
    write_slim() if sys.argv[1:] == ['--slim'] else main()
