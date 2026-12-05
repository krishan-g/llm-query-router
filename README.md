# llm-query-router

COMP 345 term project. A router looks at each question before it gets answered and sends it either to a cheap LLM (Llama 3.1 8B) or an expensive one (Llama 3.3 70B). The goal is to keep the 70B's accuracy for a fraction of its cost. We try routers built on different question representations (frozen MiniLM and BGE-large embeddings, and the 8B's own hidden states), linear and MLP probes, a fine-tuned encoder, a zero-shot prompted router, and three routing rules, on all 17,032 questions from the MATH and MMLU-Pro test sets.

Group members: Krishan Gupta (NetID: kg78), Connor Batsell (NetID: cb155)

Web demo: https://llm-query-router.vercel.app

## Quick start

We used Python 3.11.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python results.py              # prints every table in the report (~3 min)
python predict.py              # routes a random test question (inference demo, a few seconds)
```

Neither `results.py` nor `predict.py` needs an API key, a GPU, or a Hugging Face account. All the model answers and router outputs they use are already saved in the repo. The first time you run either one it downloads the 8B hidden states (~560 MB) from [Hugging Face](https://huggingface.co/datasets/krishan-g/llm-router-hidden-states) into `features/`, which is a public dataset so no login is needed. `python results.py --plot` also saves the main accuracy-vs-cost figure to `results/figures/`.

## Inference demo

```
python predict.py                                    # route a random test question
python predict.py --qid mmlupro_9131                 # route a dataset question with the hidden-state
                                                     # probe, MiniLM probe, and fine-tuned DeBERTa,
                                                     # and show what each model actually did
python predict.py "What is the derivative of x^3?"   # route a new question (MiniLM probe only)
```

For each router it shows P(8B right), P(70B right), and what all three routing rules (threshold, gain, cost-aware) would pick, using the thresholds picked on val. Question ids are in `data/questions.csv`, and `data/splits.csv` says which split each one is in. New text only goes through the MiniLM probe, since the hidden-state probe needs the 8B and DeBERTa needs its fine-tuned weights. The first time you route new text it downloads MiniLM (~90 MB).

## Examples: when routing works and when it fails

Every test question falls in one of four groups depending on which models got it right, and the router can send it to either model, so there are eight outcomes. Below is one test question for each, routed by our best router (MLP probe on the 8B hidden states, cost-aware rule, t picked on val). "How often" is the share of all 1,703 test questions that end up in that outcome with this router. Run the command to see the full question and what every router and rule decides.

| Group (share of test) | Sent to | Outcome | How often | Example | Command |
|---|---|---|---|---|---|
| Both right (36.6%) | 8B | Right at the cheap price, the best case | 3.2% | "What is three fifth of 100?" P(8B right) is 0.99 | `python predict.py --qid mmlupro_6234` |
| Both right | 70B | Right, but paid for the 70B when the 8B was enough (over-routed) | 33.4% | "If x - 3 = 6, what is the value of x?" The 8B looks fine (0.96), but the 70B answer is predicted to be cheap, so the cost-aware rule pays for it | `python predict.py --qid mmlupro_4674` |
| Only 70B right (34.2%) | 70B | Right, the case routing is for | 30.2% | "Find the generator for the finite field Z_11." P(8B right) 0.40, P(70B right) 0.77 | `python predict.py --qid mmlupro_9131` |
| Only 70B right | 8B | Wrong (under-routed) | 4.1% | A Green's Theorem line integral. The probe expects the 70B to help (0.19 vs 0.77), but predicts its answer will cost 3.4x the average extra, so the cost-aware rule keeps the 8B | `python predict.py --qid mmlupro_9253` |
| Only 8B right (3.2%) | 8B | Right | 0.4% | A multiple-choice question about what neural networks can do. P(8B right) is 0.85 | `python predict.py --qid mmlupro_742` |
| Only 8B right | 70B | Wrong, and paid more for it | 2.8% | "How many arithmetic sequences of consecutive odd integers sum to 240?" Looks hard for the 8B (0.10), but the 8B got it and the 70B didn't | `python predict.py --qid mmlupro_5073` |
| Neither right (26.0%) | 8B | Wrong, but cheap, which is the best possible here | 7.2% | "The maximum number of acute angles in a convex 10-gon..." Both probabilities are low (0.17, 0.33) | `python predict.py --qid mmlupro_262` |
| Neither right | 70B | Wrong, and paid for the 70B anyway | 18.7% | "Find the characteristic of the ring Z_3 x 3Z." The probe thinks the 70B will get it (0.62) | `python predict.py --qid mmlupro_6984` |

At this threshold the router sends 85% of questions to the 70B, since t is picked to stay within 3 points of always-70B's accuracy. The two big failure modes are paying for the 70B on questions the 8B already gets right (33.4%) and on questions neither model gets (18.7%). Telling "only the 70B gets it" apart from "neither gets it" is the hard part, which the report goes into. The web demo has the same breakdown for every router, rule, and threshold, and its "Route one question" section lets you pick random questions from each group.

## Web demo

https://llm-query-router.vercel.app replays the routers on the 1,703 test questions in the browser: the accuracy-vs-cost curve with a threshold slider, a UMAP map of the questions, and per-question routing. It is a static site in `web/` (`index.html`, `router.js` with the same routing and scoring as `router/common.py`, and `questions.json` with each router's saved test predictions). To run it locally, use `python -m http.server -d web 8000` and open http://localhost:8000 (opening `index.html` directly won't load the data). To redeploy, run `npx vercel --prod` from `web/`.

## Repository layout

```
results.py             prints every table in the report (this is the official scoring)
predict.py             inference demo
architecture.md        model and routing diagrams
router/                all the code (a Python package)
  common.py              shared stuff: paths, loading data, the split, representations, routing rules, scoring
  pilot.py               gets both models' answers, correctness, and cost for every question (API)
  resample.py            3 extra answers per question to check label noise (API)
  prompted_router.py     zero-shot prompted router (API), prompted_eval.py scores it
  extract_hidden.py      Llama 3.1 8B hidden states (GPU)
  finetune_encoder.py    fine-tuned DeBERTa-v3-base router (GPU)
  mlp_probe.py           MLP probe on a frozen representation
  linear_probe.py        linear probe on a frozen representation
web/                   the web demo (static site, see above)
report/                the final report (report.tex, report.pdf, figures/) and umap_figure.py
slides/                the presentation slides
notebooks/
  full_demo.ipynb        walkthrough of the final results
  pilot_demo.ipynb       the 400-question pilot (kept as a record, doesn't run anymore)
  colab_*.ipynb          the two GPU jobs (extract_hidden, finetune_encoder) as Colab notebooks
data/                  inputs and everything we got from the APIs
  questions.csv          the 17,032 questions (MATH and MMLU-Pro test sets)
  labels.csv             whether each model got each question right, and what it cost
  splits.csv             80/10/10 train / val / test split, stratified by dataset
  llama-8b.jsonl, llama-70b.jsonl   every answer from the labeling run
  pilot_results.csv      headroom table from the labeling run
  prompted.jsonl         the prompted router's probabilities and cost per question
  samples.csv            3 extra answers per question and model (correctness and cost)
features/              cached question representations
  embeddings_minilm.npz, embeddings_bge.npz   frozen sentence embeddings
  hidden_llama8b.npz     8B hidden states (not in git, downloaded from Hugging Face)
results/               router outputs
  mlp/<feature>/         MLP probe for each representation: weights, curves, summary, plot
  linear/<feature>/      linear probe for each representation: curves, summary, plot
  finetuned/             fine-tuned DeBERTa predictions
  prompted/              prompted router curves, summary, and plot
  figures/               the main accuracy-vs-cost figure
```

`<feature>` is `minilm`, `bge`, or `hidden`.

## Pipeline

Run everything from the repo root. Every step's output is already in the repo (or on Hugging Face), so you don't need to re-run anything to reproduce the results. `python results.py` is enough.

| Step | Command | What it does | Output |
|---|---|---|---|
| 1. Label data | `python -m router.pilot` | Sends every question to both Llamas (DeepInfra API), grades the answers, and records the costs | `data/` |
| 2a. Sentence embeddings | (cached by `router.common` the first time) | Embeds the questions with frozen MiniLM or BGE-large | `features/embeddings_*.npz` |
| 2b. Hidden states | `notebooks/colab_extract_hidden.ipynb` (GPU) | Runs the 8B over each question's prompt and keeps the last-token hidden state from layers 8, 16, 24, 32 | `features/hidden_llama8b.npz` (on Hugging Face) |
| 3. MLP probe | `python -m router.mlp_probe [minilm\|bge\|hidden]` | 80/10/10 split, hyperparameter search on val, 3-seed MLP probe, all three routing rules | `data/splits.csv`, `results/mlp/<feature>/` |
| 3. Linear probe | `python -m router.linear_probe [minilm\|bge\|hidden]` | Logistic regression probe, weight decay picked on val, all three routing rules | `results/linear/<feature>/` |
| 3. Prompted router | `python -m router.prompted_router`, then `python -m router.prompted_eval` | Zero-shot: asks the 8B whether each model would get the question right, using the Yes/No log-probs | `data/prompted.jsonl`, `results/prompted/` |
| 3. Fine-tuned encoder | `notebooks/colab_finetune_encoder.ipynb` (GPU) | Fine-tunes DeBERTa-v3-base end to end as the router | `results/finetuned/` |
| 3. Extra answers | `python -m router.resample`, then `--slim` | Asks both models 3 more times per question (temperature 0.7) to check label noise | `data/samples.csv` (full answers in `data/samples_*.jsonl`, not in git) |
| 4. Results | `python results.py` | Scores every router the same way and prints all the tables | terminal, `results/figures/` |

Only the API steps need a key: set it with `export DEEPINFRA_API_KEY=...` (or put it in `.env` and run `set -a; source .env; set +a`) before running them. Re-running them costs money and their outputs are already saved, so you don't need to. `results.py` is the official scoring we use in the report. The outputs in `results/` use the same method, and `results.py` also adds the baselines, the kNN router, the cascade, and the label noise analysis.

## Method

- Labels: for each question, whether the 8B and the 70B got it right, and what each answer cost.
- Probes: a linear or one-hidden-layer MLP head takes the question representation and predicts P(8B correct) and P(70B correct). Trained with binary cross entropy summed over the two models and Adam.
- Routing rules: threshold rule (8B if P(8B) > t, otherwise 70B), gain rule (70B if P(70B) - P(8B) > t, otherwise 8B), and cost-aware rule (70B if the predicted gain per extra dollar is above t, where we also predict how much each model's answer will cost). Sweeping t gives an accuracy-vs-cost curve.
- Other routers: kNN on embeddings, DeBERTa-v3-base fine-tuned end to end, the zero-shot prompted router, and a cascade that looks at the 8B's answer before deciding.
- Evaluation: t is picked on val (cheapest t within 3 points of always-70B) and then used on test. Each router's own cost is added in (the prompted router's API calls, and the 8B's input tokens for hidden states). Baselines: always-8B, always-70B, oracle (cheapest model that gets it right, or the 8B if neither does), random, and a length heuristic.

Llama 3.1 8B and Llama 3.3 70B are used under the Llama 3.1 / 3.3 Community Licenses.
