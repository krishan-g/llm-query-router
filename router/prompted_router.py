# Prompted router: zero-shot, no training. Llama 3.1 8B reads each question and is asked whether a
# small (8B) and a large (70B) model would answer it correctly. Instead of trusting the generated
# word, we score the two possible first answer tokens directly: the completions endpoint with
# echo=True returns the log-prob of every prompt token, so appending "Yes" or "No" after the
# assistant header gives log P(Yes | question) and log P(No | question). P(correct) is the softmax
# of the two. That is 4 prefill calls per question (2 models x 2 answers), all counted as router cost.
# Runs on the val and test splits only (nothing is trained) and writes data/prompted.jsonl,
# resuming from it if interrupted. `python -m router.prompted_router test` scores 16 questions and prints them.
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from openai import OpenAI

from .pilot import DEEPINFRA_API_KEY, MODELS, ROOT, load_questions

ROUTER = 'llama-8b'            # which candidate acts as the router; its tokens count as router cost
MAX_WORKERS = 32
OUT = ROOT / 'prompted.jsonl'

SIZES = {'llama-8b': 'small 8-billion-parameter', 'llama-70b': 'large 70-billion-parameter'}
SYSTEM = 'You are a difficulty rater. You never solve the question. You reply with exactly one word: yes or no.'
TEMPLATE = ('<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>'
            '<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>'
            '<|start_header_id|>assistant<|end_header_id|>\n\n')


def question_text(r):
    # The question, plus lettered options for MMLU-Pro
    text = r.question
    if isinstance(r.options, str):
        text += '\n' + '\n'.join(f'{"ABCDEFGHIJ"[i]}. {o}' for i, o in enumerate(json.loads(r.options)))
    return text


def prefix(r, key):
    # Full Llama 3.1 chat prompt up to the assistant's first token, asking about one model size
    user = (f'{question_text(r)}\n\nWould a {SIZES[key]} language model answer this question correctly? '
            f'Answer with one word: yes or no.')
    return TEMPLATE.format(system=SYSTEM, user=user)


def logprob_of(client, text, answer):
    # log P(answer | text): send text+answer with echo=True and read the log-prob of the last prompt token.
    # Returns (logprob, cost of the call).
    mid, pin, pout = MODELS[ROUTER]
    c = client.completions.create(model=mid, prompt=text + answer, max_tokens=1, temperature=0, logprobs=1, echo=True)
    lp, u = c.choices[0].logprobs, c.usage
    # the echoed prompt tokens come first; the generated token is last
    i = len(lp.tokens) - 2
    assert lp.tokens[i].strip() == answer, (lp.tokens[i - 2:i + 2], answer)
    cost = getattr(u, 'estimated_cost', None) or (u.prompt_tokens * pin + u.completion_tokens * pout) / 1e6
    return lp.token_logprobs[i], cost


def ask(client, r):
    t0 = time.time()
    rec = {'qid': r.name, 'router_cost': 0.0}
    for key in MODELS:
        text = prefix(r, key)
        ly, cy = logprob_of(client, text, 'Yes')
        ln, cn = logprob_of(client, text, 'No')
        rec[f'p_{key}'] = 1 / (1 + math.exp(ln - ly))      # softmax over {Yes, No}
        rec[f'logp_yes_{key}'], rec[f'logp_no_{key}'] = ly, ln
        rec['router_cost'] += cy + cn
    rec['latency'] = time.time() - t0
    return rec


def main():
    Q = load_questions()
    split = pd.read_csv(ROOT / 'splits.csv').set_index('qid').split
    todo = [q for q in Q.index if split.get(q) in ('val', 'test')]
    client = OpenAI(api_key=DEEPINFRA_API_KEY, base_url='https://api.deepinfra.com/v1/openai', max_retries=5)

    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        lab = pd.read_csv(ROOT / 'labels.csv').set_index('qid')
        ids = [q for q in todo if q.startswith('math')][:8] + [q for q in todo if q.startswith('mmlu')][:8]
        for q in ids:
            rec = ask(client, Q.loc[q])
            print(f"{q:13s} p8={rec['p_llama-8b']:.2f} p70={rec['p_llama-70b']:.2f} | "
                  f"true 8b={lab.loc[q, 'llama-8b']} 70b={lab.loc[q, 'llama-70b']} | "
                  f"${rec['router_cost']:.6f} {rec['latency']:.1f}s")
        return

    done = set()
    if OUT.exists():
        with open(OUT) as f:
            done = {json.loads(line)['qid'] for line in f}
    todo = [q for q in todo if q not in done]
    print(f'prompted router: {len(done)} done, {len(todo)} to go')

    with open(OUT, 'a') as f, ThreadPoolExecutor(MAX_WORKERS) as ex:
        for n, rec in enumerate(ex.map(lambda q: ask(client, Q.loc[q]), todo), 1):
            f.write(json.dumps(rec) + '\n')
            f.flush()
            if n % 500 == 0:
                print(f'{n}/{len(todo)}')
    print('prompted router: complete')


if __name__ == '__main__':
    main()
