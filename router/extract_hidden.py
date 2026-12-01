"""
Get Llama 3.1 8B's hidden states for every question, to use as the router's representation.

Each question is formatted exactly like the 8B saw it in the pilot, and we keep the hidden state at the
last prompt token (right before the model starts answering) from a few layers. Nothing is generated, so
it's one forward pass per question. Needs a GPU (we used a Colab A100), and loads in 4-bit on GPUs
under ~20 GB.

Reads data/questions.csv, writes features/hidden_llama8b.npz.

    python router/extract_hidden.py [model_id] [n_questions]
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE = Path(__file__).resolve().parent.parent
DATA = BASE / 'data'
FEATURE_DIR = BASE / 'features'
MODEL = 'unsloth/Meta-Llama-3.1-8B-Instruct'   # ungated copy of meta-llama/Llama-3.1-8B-Instruct
LAYERS = [8, 16, 24, 32]
BATCH_TOKENS = 16384   # max padded tokens per batch, so long questions get smaller batches


def prompt(r):
    """
    The pilot's prompt (copied from pilot.py so this runs on Colab without the API packages).
    """
    if r.dataset == 'math':
        return (f"Solve this problem. Reason briefly, then put the final answer on the last line "
                f"as \\boxed{{answer}}.\n\n{r.question}")
    opts = '\n'.join(f'{"ABCDEFGHIJ"[i]}. {o}' for i, o in enumerate(json.loads(r.options)))
    return (f"Answer this multiple choice question. Reason briefly, then end with a line "
            f"\"Answer: X\".\n\n{r.question}\n\n{opts}")


def load_model(name):
    """
    Load the model in bf16, or 4-bit when the GPU is too small for bf16.
    """
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device == 'cuda' and torch.cuda.get_device_properties(0).total_memory < 20e9:
        from transformers import BitsAndBytesConfig
        q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16)
        model = AutoModelForCausalLM.from_pretrained(name, quantization_config=q, device_map='auto')
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(device)
    return model.eval(), device


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else MODEL
    Q = pd.read_csv(DATA / 'questions.csv').set_index('qid')
    if len(sys.argv) > 2:
        Q = Q.iloc[:int(sys.argv[2])]
    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = 'left'   # so the last position of every row is the last prompt token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model, device = load_model(name)
    layers = [l for l in LAYERS if l <= model.config.num_hidden_layers]

    texts = [tok.apply_chat_template([{'role': 'user', 'content': prompt(r)}], tokenize=False,
                                     add_generation_prompt=True) for r in Q.itertuples()]
    lengths = np.array([len(tok(t, add_special_tokens=False)['input_ids']) for t in texts])
    order = np.argsort(lengths)   # similar lengths per batch, less padding
    batches, cur = [], []
    for i in order:
        if cur and (len(cur) + 1) * lengths[i] > BATCH_TOKENS:
            batches.append(cur)
            cur = []
        cur.append(i)
    batches.append(cur)

    H = np.zeros((len(Q), len(layers), model.config.hidden_size), dtype=np.float16)
    done = 0
    with torch.no_grad():
        for n, idx in enumerate(batches):
            enc = tok([texts[i] for i in idx], return_tensors='pt', padding=True,
                      add_special_tokens=False).to(device)
            # model.model skips the output layer since we only need hidden states
            hs = model.model(**enc, output_hidden_states=True).hidden_states   # embeddings + one per layer
            H[idx] = torch.stack([hs[l][:, -1] for l in layers], 1).float().cpu().numpy()
            del hs
            done += len(idx)
            if n % 50 == 0:
                print(f'{done}/{len(Q)}  (longest in batch: {lengths[idx[-1]]} tokens)', flush=True)
    FEATURE_DIR.mkdir(exist_ok=True)
    np.savez(FEATURE_DIR / 'hidden_llama8b.npz', qid=Q.index.to_numpy(dtype=object), layers=np.array(layers), H=H)
    print('saved', H.shape)


if __name__ == '__main__':
    main()
