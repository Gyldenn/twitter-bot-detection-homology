# Twitter Bot Detection via Persistent Homology

A bot detection system that uses **topological data analysis (TDA)** — specifically
persistent homology — to characterize the structural role of each user within the
Twitter interaction network. The core hypothesis is that bots and humans occupy
topologically distinct positions in the social graph: bots tend to sit at the
center of star-like subgraphs with no lateral connections between their neighbors,
while human users are embedded in denser local communities with closed triangles
and cycles. The Vietoris-Rips filtration makes this intuition quantitatively precise.

---

## Motivation

Most bot detection approaches rely on surface-level profile signals (follower counts,
account age, tweet frequency) or on content analysis. These features are relatively
easy for bot operators to game. Network-topology-based features are harder to
manipulate because they emerge from the collective behavior of thousands of accounts,
not from a single account's own choices.

Persistent homology extracts topology from the *shape* of a node's local neighborhood
across multiple scales, rather than at a single fixed resolution. This multi-scale
perspective is especially useful in social networks, where relevant structure exists
at the level of direct connections (H0) and closed triangles or longer cycles (H1).

---

## Dataset

The data comes from **TwiBot-22**, a large-scale Twitter bot detection benchmark.
Because computing persistent homology on the full graph (≈1M users, 170M edges) is
intractable, we work with a pre-filtered subgraph that retains the most densely
connected users:

| File | Description | Size |
|---|---|---|
| `datos/edge_filtrado.csv` | Undirected edge list after filtering | 26,861 edges |
| `datos/label_filtrado_final.csv` | Ground-truth bot / human labels | 18,972 users |
| `datos/users_filtrados_por_edge.json` | User profile metrics | 18,972 users |

Label distribution in the filtered subgraph: **33.4% bots**, **66.6% humans**.

> The raw data files (`edge.csv`, `user.json`, etc.) are not tracked by git due to
> their size (6–7 GB). See the `datos/` directory for the working subset.

---

## Method

### Feature extraction

Three complementary feature sets are computed for each user:

**1. Graph-theoretic features** (`src/node_features.py`)

Standard network science descriptors that capture the immediate structural role
of each node:

- Degree and log-degree
- Local clustering coefficient
- Ego graph size, edge count, density, and triangle count

**2. Persistent homology features** (`src/homology_features.py`)

For each user *v*, we extract the ego graph *G_v* — the subgraph induced by *v*
and all nodes reachable within one hop — and build a **Vietoris-Rips complex** using
the shortest-path distance matrix as the filtration parameter. A simplex
*σ = {v₀, v₁, ..., vₖ}* enters the filtration at scale *ε = max dist(vᵢ, vⱼ)*.

We compute persistence diagrams in dimensions 0 and 1:

- **H0** — connected components. Born when a node is added, dies when it merges
  into an existing component. High H0 entropy indicates many short-lived components
  (typical of star-shaped bot neighborhoods).
- **H1** — independent cycles. Born when a cycle closes that is not the boundary
  of a 2-simplex, dies when it is filled in. Persistent H1 features indicate
  genuine social triangles and loops.

Each diagram is summarized with five statistics per dimension (10 features total):

| Statistic | Description |
|---|---|
| `h{d}_count` | Total number of (birth, death) pairs |
| `h{d}_max_lifetime` | Length of the most persistent feature |
| `h{d}_mean_lifetime` | Mean feature lifetime (finite pairs only) |
| `h{d}_std_lifetime` | Standard deviation of finite lifetimes |
| `h{d}_entropy` | Persistence entropy (Atienza et al., 2020) |

**3. Profile features** (`src/data_loader.py`)

Raw account-level metrics from the Twitter API:

- `followers_count`, `following_count`, `tweet_count`, `listed_count`, `verified`

### Classifier

The three feature sets are concatenated into a single matrix and fed to a
**Random Forest** with balanced class weights (to handle the 2:1 human/bot
imbalance). Features are standardized within a `sklearn.pipeline.Pipeline`
to prevent data leakage during cross-validation.

Hyperparameters: 300 trees, max depth 15, min samples per leaf 2.

Evaluation uses **stratified 5-fold cross-validation** to preserve the class ratio
in each fold and report variance across splits.

---

## Repository structure

```
.
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # load edges, labels, user profiles
│   ├── graph_builder.py      # build and inspect the NetworkX graph
│   ├── node_features.py      # degree, clustering, ego graph statistics
│   ├── homology_features.py  # Vietoris-Rips persistent homology
│   └── pipeline.py           # feature assembly, training, evaluation
├── notebooks/
│   └── analysis.ipynb        # end-to-end walkthrough with plots
├── datos/
│   ├── edge_filtrado.csv
│   ├── label_filtrado_final.csv
│   └── users_filtrados_por_edge.json
├── requirements.txt
└── .gitignore
```

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

GUDHI is the main dependency for persistent homology. It has binary wheels for
Linux, macOS, and Windows on PyPI, so a plain `pip install gudhi` works in most
environments.

---

## Usage

### Quick start (full pipeline)

```python
from src.pipeline import run

results, importances = run(
    edge_path="datos/edge_filtrado.csv",
    label_path="datos/label_filtrado_final.csv",
    user_path="datos/users_filtrados_por_edge.json",
)

print(results)
print(importances.head(10))
```

### Step by step

```python
import logging
logging.basicConfig(level=logging.INFO)

from src.data_loader import load_all
from src.graph_builder import build_graph, graph_summary
from src.node_features import all_graph_features
from src.homology_features import compute_homology_features
from src.pipeline import build_feature_matrix, cross_validate_classifier

# 1. Load data
edges, labels, profile_feats = load_all(
    "datos/edge_filtrado.csv",
    "datos/label_filtrado_final.csv",
    "datos/users_filtrados_por_edge.json",
)

# 2. Build graph
G = build_graph(edges)
print(graph_summary(G))

# 3. Extract features
graph_feats = all_graph_features(G)
hom_feats   = compute_homology_features(G, ego_radius=1, max_dim=1)

# 4. Assemble and evaluate
X, y, feat_names = build_feature_matrix(graph_feats, hom_feats, profile_feats, labels)
results = cross_validate_classifier(X, y, n_splits=5)
print(results)
```

The interactive notebook `notebooks/analysis.ipynb` contains the same steps with
visualizations of the degree distribution, feature comparisons between bots and
humans, and a ranked feature importance chart.

---

## References

Atienza, N., Gonzalez-Diaz, R., & Soriano-Trigueros, M. (2020).
A new entropy based summary function for topological data analysis.
*Electronic Notes in Mathematics*, 78, 17–26.

Feng, S., Wan, H., Wang, N., Li, J., & Luo, M. (2022).
TwiBot-22: Towards Graph-Based Twitter Bot Detection.
*Advances in Neural Information Processing Systems*, 35.

Otter, N., Porter, M. A., Tillmann, U., Grindrod, P., & Harrington, H. A. (2017).
A roadmap for the computation of persistent homology.
*EPJ Data Science*, 6(1), 17.

The Maria Computational Topology Library (GUDHI): [gudhi.inria.fr](https://gudhi.inria.fr)
