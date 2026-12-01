# Models / Workflow

```mermaid
flowchart LR
    Q[Query] --> E["Frozen representation<br/>MiniLM (384) / BGE-large (1024) /<br/>Llama 3.1 8B layer 24 (4096)"] --> X[x: d-dim] --> H[Router head] --> P["P(8B correct)<br/>P(70B correct)"] --> R{"Routing rule<br/>(threshold / gain / cost-aware)"}
    R -- 8B --> C[Llama 8B]
    R -- 70B --> D[Llama 70B]
```

`d` is 384, 1024, or 4096 depending on the representation. We also compare DeBERTa-v3-base fine-tuned end to end (the whole encoder gets trained, not just a head) and a zero-shot prompted router (no training).

## Linear probe

```mermaid
flowchart LR
    subgraph IN["input x (d)"]
        direction TB
        x1((x1)) ~~~ xd((...)) ~~~ xn((xd))
    end
    subgraph OUT["output (2)"]
        direction TB
        o1(("P(8B)")) ~~~ o2(("P(70B)"))
    end
    IN --> A["affine d to 2"] --> S["sigmoid"] --> OUT
```

```mermaid
flowchart LR
    D[<b>Data</b><br/>x: standardized d-dim representation<br/>y: 8B correct?, 70B correct?] --> M[<b>Model</b><br/>affine, sigmoid] --> L[<b>Loss</b><br/>BCE per output<br/>summed over models] --> O[<b>Optimizer</b><br/>Adam, full batch<br/>weight decay picked on val]
```

## MLP probe

```mermaid
flowchart LR
    subgraph IN["input x (d)"]
        direction TB
        x1((x1)) ~~~ xd((...)) ~~~ xn((xd))
    end
    subgraph HID["hidden h (k)"]
        direction TB
        h1((h1)) ~~~ hd((...)) ~~~ hn((hk))
    end
    subgraph OUT["output (2)"]
        direction TB
        o1(("P(8B)")) ~~~ o2(("P(70B)"))
    end
    IN --> A1["affine d to k"] --> R["ReLU"] --> DO["Dropout"] --> HID
    HID --> A2["affine k to 2"] --> S["sigmoid"] --> OUT
```

```mermaid
flowchart LR
    D[<b>Data</b><br/>x: standardized d-dim representation<br/>y: 8B correct?, 70B correct?] --> M[<b>Model</b><br/>affine, ReLU, dropout<br/>affine, sigmoid] --> L[<b>Loss</b><br/>BCE per output<br/>summed over models] --> O[<b>Optimizer</b><br/>Adam, mini-batch 32<br/>early stopping, grid search on val<br/>3 seeds, outputs averaged]
```

Hidden size `k` and dropout are picked on val for each representation. We ended up with k = 64 for MiniLM and BGE-large, k = 32 for the 8B hidden states, and dropout 0.3 (see `results/mlp/<feature>/summary.json`).

## Routing rules

Each rule has a threshold t. Sweeping t gives the accuracy-vs-cost curve, and the t we actually use is the cheapest one within 3 points of always-70B on val.

- Threshold: the cheapest model with P(correct) > t, otherwise the most expensive (t from 0 to 1).
- Gain: the 70B if P(70B) - P(8B) > t, otherwise the 8B (t from -1 to 1).
- Cost-aware: the 70B if (P(70B) - P(8B)) / predicted extra cost of the 70B's answer > t. We predict the extra cost from the same representation (ridge regression on log cost, fit on train).
