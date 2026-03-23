"""
Persistent homology feature extraction using the Vietoris-Rips filtration.

For each user in the network, we extract their ego graph (the subgraph
induced by the user and their immediate neighbors) and build a Vietoris-Rips
simplicial complex using shortest-path distances as the filtration parameter.
The resulting persistence diagrams in dimensions 0 and 1 capture how the
topology of each user's local neighborhood evolves as we progressively
connect nodes at increasing scales.

Intuition
---------
- H0 (connected components): reflects how fragmented a user's social circle
  is. Bots often sit at the center of star graphs whose leaves never connect
  to each other, producing many short-lived H0 classes.
- H1 (independent cycles): reflects the presence of social "triangles" and
  closed loops. Human communities tend to form denser structures with more
  persistent H1 features.

We summarize each persistence diagram with five scalar statistics per
dimension: feature count, maximum lifetime, mean lifetime, standard
deviation of lifetimes, and persistence entropy (Atienza et al., 2020).

References
----------
Atienza, N., Gonzalez-Diaz, R., & Soriano-Trigueros, M. (2020).
    A new entropy based summary function for topological data analysis.
    Electronic Notes in Mathematics, 78, 17–26.

Otter, N., Porter, M. A., Tillmann, U., Grindrod, P., & Harrington, H. A.
    (2017). A roadmap for the computation of persistent homology.
    EPJ Data Science, 6(1), 17.
"""

import logging
from typing import Dict, List, Optional, Tuple

import gudhi
import networkx as nx
import numpy as np
import pandas as pd
from tqdm import tqdm

logger = logging.getLogger(__name__)

# Type alias: maps homology dimension → (N, 2) birth/death array
PersistenceDiagram = Dict[int, np.ndarray]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _distance_matrix(G: nx.Graph) -> Tuple[List, np.ndarray]:
    """
    Compute the all-pairs shortest-path distance matrix for a small graph.

    Disconnected node pairs receive a distance of n+1, which ensures they
    are connected last in the Vietoris-Rips filtration but do not produce
    spurious features.

    Parameters
    ----------
    G : nx.Graph

    Returns
    -------
    nodes : list
        Ordered node list corresponding to matrix rows/columns.
    D : np.ndarray of shape (n, n)
    """
    nodes = list(G.nodes())
    n = len(nodes)
    idx = {v: i for i, v in enumerate(nodes)}

    D = np.full((n, n), fill_value=float(n + 1))
    np.fill_diagonal(D, 0.0)

    for source, lengths in nx.shortest_path_length(G):
        i = idx[source]
        for target, dist in lengths.items():
            D[i][idx[target]] = dist

    return nodes, D


def _persistence_entropy(lifetimes: np.ndarray) -> float:
    """
    Compute the Shannon entropy of the lifetime distribution.

    Defined as H = -sum(p_i * log(p_i)) where p_i = L_i / sum(L),
    following Atienza et al. (2020). Returns 0 for empty or degenerate
    diagrams.
    """
    if lifetimes.size == 0 or lifetimes.sum() == 0:
        return 0.0
    p = lifetimes / lifetimes.sum()
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))


# ---------------------------------------------------------------------------
# Core computation
# ---------------------------------------------------------------------------


def persistence_diagram(G: nx.Graph, max_dim: int = 1) -> Optional[PersistenceDiagram]:
    """
    Compute the Vietoris-Rips persistence diagram for a graph.

    The filtration is parameterized by the shortest-path distance between
    nodes. A simplex σ enters the filtration at the maximum pairwise
    distance among its vertices.

    Parameters
    ----------
    G : nx.Graph
        Input graph. Should be small (ego graphs typically have < 20 nodes).
    max_dim : int
        Highest homology dimension to compute. 1 captures loops; 2 adds
        voids. For speed and interpretability, 1 is usually sufficient.

    Returns
    -------
    dict mapping int → np.ndarray of shape (N, 2), or None if the graph
    has fewer than 3 nodes (no interesting topology possible).
    """
    if G.number_of_nodes() < 3:
        return None

    _, D = _distance_matrix(G)
    max_edge = float(G.number_of_nodes() + 2)  # cap for disconnected pairs

    rips = gudhi.RipsComplex(distance_matrix=D, max_edge_length=max_edge)
    st = rips.create_simplex_tree(max_dimension=max_dim + 1)
    st.compute_persistence()

    diagram: PersistenceDiagram = {}
    for dim in range(max_dim + 1):
        intervals = st.persistence_intervals_in_dimension(dim)
        diagram[dim] = (
            np.array(intervals, dtype=float)
            if len(intervals) > 0
            else np.empty((0, 2), dtype=float)
        )

    return diagram


def diagram_to_features(
    diagram: Optional[PersistenceDiagram],
    dims: Tuple[int, ...] = (0, 1),
) -> Dict[str, float]:
    """
    Summarize a persistence diagram as a fixed-length feature vector.

    For each homology dimension we compute:
      - ``count``        : total number of (birth, death) pairs
      - ``max_lifetime`` : length of the most persistent feature
      - ``mean_lifetime``: mean length over finite-lifetime features
      - ``std_lifetime`` : standard deviation of finite lifetimes
      - ``entropy``      : persistence entropy

    Infinite death values (the last H0 class that never dies) are
    excluded from lifetime statistics but counted in ``count``.

    Parameters
    ----------
    diagram : dict or None
        Output of :func:`persistence_diagram`.
    dims : tuple of int
        Homology dimensions to include.

    Returns
    -------
    dict
        Keys follow the pattern ``h{dim}_{statistic}``.
    """
    features: Dict[str, float] = {}

    for dim in dims:
        prefix = f"h{dim}"

        if diagram is None or dim not in diagram or len(diagram[dim]) == 0:
            for stat in ("count", "max_lifetime", "mean_lifetime", "std_lifetime", "entropy"):
                features[f"{prefix}_{stat}"] = 0.0
            continue

        intervals = diagram[dim]
        features[f"{prefix}_count"] = float(len(intervals))

        finite = intervals[np.isfinite(intervals[:, 1])]
        lifetimes = finite[:, 1] - finite[:, 0] if len(finite) > 0 else np.array([])

        features[f"{prefix}_max_lifetime"] = float(lifetimes.max()) if len(lifetimes) else 0.0
        features[f"{prefix}_mean_lifetime"] = float(lifetimes.mean()) if len(lifetimes) else 0.0
        features[f"{prefix}_std_lifetime"] = float(lifetimes.std()) if len(lifetimes) else 0.0
        features[f"{prefix}_entropy"] = _persistence_entropy(lifetimes)

    return features


# ---------------------------------------------------------------------------
# Batch computation
# ---------------------------------------------------------------------------


def compute_homology_features(
    G: nx.Graph,
    ego_radius: int = 1,
    max_dim: int = 1,
) -> pd.DataFrame:
    """
    Compute persistent homology features for every node in the graph.

    For each node we extract its ego graph (the node, its neighbors up
    to `ego_radius` hops, and all edges between them), run the
    Vietoris-Rips filtration, and summarize the resulting persistence
    diagram as a fixed-length numeric vector.

    Parameters
    ----------
    G : nx.Graph
        The full interaction graph.
    ego_radius : int
        Hop radius for ego graph extraction. Radius 1 is the most common
        choice; radius 2 is richer but significantly slower.
    max_dim : int
        Maximum homology dimension. 1 is a good default; increasing to 2
        adds void features at the cost of much higher compute.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by node ID. Shape: (n_nodes, 10) for
        max_dim=1 (5 statistics × 2 dimensions).
    """
    nodes = list(G.nodes())
    logger.info(
        "Computing Vietoris-Rips persistence diagrams for %d nodes "
        "(ego_radius=%d, max_dim=%d) ...",
        len(nodes),
        ego_radius,
        max_dim,
    )

    records = {}
    for node in tqdm(nodes, desc="Homology features", unit="node"):
        ego = nx.ego_graph(G, node, radius=ego_radius)
        diag = persistence_diagram(ego, max_dim=max_dim)
        records[node] = diagram_to_features(diag)

    df = pd.DataFrame.from_dict(records, orient="index")
    logger.info("Homology feature matrix: %s", df.shape)
    return df
