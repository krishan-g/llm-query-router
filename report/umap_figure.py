"""
UMAP of the test questions' representations.

Two columns (MiniLM sentence embeddings, 8B layer-24 hidden states) and two rows. The top row colors
each question by which model solves it, the bottom row by dataset, so the reader can see that the
clusters are datasets and subjects rather than outcome groups. Writes results/figures/umap_embeddings.png
and prints, for the hidden-state map, what each of its three islands contains (k-means on the 2-D
projection), which is where the cluster numbers in the failure analysis come from.

    PYTHONPATH=. python report/umap_figure.py
"""
import numpy as np
import pandas as pd
import umap
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from router import common as cm

OUT = cm.RESULTS / 'figures' / 'umap_embeddings.png'
SEED = 0

df = cm.load()
te = df[df.split == 'test']
C = te[cm.MODELS].to_numpy(bool)
group = np.select([C[:, 0] & C[:, 1], ~C[:, 0] & C[:, 1], C[:, 0] & ~C[:, 1]],
                  ['Both solve', 'Only 70B solves', 'Only 8B solves'], 'Neither solves')
dataset = np.where(te.dataset == 'math', 'MATH', 'MMLU-Pro')

# Only-70B is the group a router has to find, so it is the one dark color, drawn on top.
GROUPS = {'Both solve':      dict(color='#B9CDEB', z=1),
          'Neither solves':  dict(color='#D9D9D6', z=1),
          'Only 8B solves':  dict(color='#8FA6C9', z=2),
          'Only 70B solves': dict(color='#0B2A5B', z=3)}
DATASETS = {'MMLU-Pro': dict(color='#B9CDEB', z=1),
            'MATH':     dict(color='#C97B3A', z=2)}

panels = [('MiniLM sentence embedding (384-d)', cm.embeddings(te, 'minilm')),
          ('Llama 3.1 8B hidden state, layer 24 (4096-d)', cm.hidden_states(te))]
proj = []
for _, X in panels:
    X = (X - X.mean(0)) / (X.std(0) + 1e-6)
    proj.append(umap.UMAP(n_components=2, metric='cosine', random_state=SEED).fit_transform(X))


def scatter(ax, Z, labels, style, counts):
    for name, s in sorted(style.items(), key=lambda kv: kv[1]['z']):
        m = labels == name
        lab = f'{name} ({m.mean():.0%})' if counts else name
        ax.scatter(Z[m, 0], Z[m, 1], s=6, c=s['color'], zorder=s['z'], linewidths=0, label=lab)
    ax.set_xticks([]); ax.set_yticks([])
    for side in ax.spines.values():
        side.set_color('#D0D0CC')


fig, axes = plt.subplots(2, 2, figsize=(11, 9.6), dpi=200)
for j, ((title, _), Z) in enumerate(zip(panels, proj)):
    scatter(axes[0, j], Z, group, GROUPS, counts=True)
    scatter(axes[1, j], Z, dataset, DATASETS, counts=True)
    axes[0, j].set_title(title, fontsize=11, loc='left')
axes[0, 0].set_ylabel('Colored by which model solves the question', fontsize=10)
axes[1, 0].set_ylabel('Colored by dataset', fontsize=10)
for row in (0, 1):
    h, l = axes[row, 0].get_legend_handles_labels()
    axes[row, 1].legend(h, l, frameon=False, fontsize=9, markerscale=2.5, loc='upper left',
                        bbox_to_anchor=(1.01, 1.0))
fig.suptitle('Test questions (n = 1,703) projected to two dimensions with UMAP', fontsize=12, x=0.01, ha='left')
fig.tight_layout(rect=(0, 0, 1, 0.96))
fig.savefig(OUT, bbox_inches='tight')
print('saved', OUT)

# What is in each island of the hidden-state map. Three clusters on the 2-D projection: one is MATH,
# the other two split MMLU-Pro into calculation-heavy and verbal subjects.
labels = KMeans(3, n_init=10, random_state=SEED).fit_predict(proj[1])
only70 = group == 'Only 70B solves'
print('\nHidden-state map, k-means with 3 clusters on the projection:')
for k in np.argsort([-np.mean(dataset[labels == k] == 'MATH') for k in range(3)]):
    m = labels == k
    subj = pd.Series(te.subject[m & (dataset == 'MMLU-Pro')]).value_counts().head(5)
    print(f'  cluster of {m.sum()} questions: {np.mean(dataset[m] == "MATH"):.0%} MATH, '
          f'{only70[m].mean():.0%} only-70B; top MMLU-Pro subjects: '
          + ', '.join(f'{s} {n}' for s, n in subj.items()))
