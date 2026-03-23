"""
Graph-theoretic per-node feature extraction.

These features capture the local structural role of each user within
the interaction network. Bots tend to exhibit low clustering (star-like
topologies with no mutual connections between followers) and abnormal
degree distributions, making these metrics useful complements to the
topological features derived from persistent homology.
"""

import logging

import networkx as nx
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def degree_features(G: nx.Graph) -> pd.DataFrame:
    """
    Compute degree and log-degree for each node.

    The log transform compresses the heavy tail of the degree
    distribution without clipping extreme values.

    Returns
    -------
    pd.DataFrame
        Columns: degree, log_degree
    """
    degrees = dict(G.degree())
    df = pd.DataFrame.from_dict(degrees, orient="index", columns=["degree"])
    df["log_degree"] = np.log1p(df["degree"])
    return df


def clustering_features(G: nx.Graph) -> pd.DataFrame:
    """
    Compute the local clustering coefficient for each node.

    The clustering coefficient measures the fraction of a node's
    neighbor pairs that are also connected to each other. Bots
    systematically score near zero because their followers do not
    follow each other.

    Returns
    -------
    pd.DataFrame
        Columns: clustering_coeff
    """
    clustering = nx.clustering(G)
    return pd.DataFrame.from_dict(
        clustering, orient="index", columns=["clustering_coeff"]
    )


def ego_graph_features(G: nx.Graph, radius: int = 1) -> pd.DataFrame:
    """
    Compute structural statistics of each node's ego graph.

    The ego graph of a node v at radius r contains v and all nodes
    reachable within r hops, along with every edge between them.
    Its density and triangle count capture how "clique-like" a user's
    immediate social circle is.

    Parameters
    ----------
    G : nx.Graph
    radius : int
        Hop radius. Radius 1 is the immediate neighborhood; radius 2
        includes neighbors of neighbors.

    Returns
    -------
    pd.DataFrame
        Columns: ego_size, ego_edges, ego_density, ego_triangles
    """
    records = {}
    for node in G.nodes():
        ego = nx.ego_graph(G, node, radius=radius)
        n = ego.number_of_nodes()
        m = ego.number_of_edges()
        max_edges = n * (n - 1) / 2 if n > 1 else 1
        records[node] = {
            "ego_size": n,
            "ego_edges": m,
            "ego_density": m / max_edges,
            "ego_triangles": sum(nx.triangles(ego).values()) // 3,
        }

    logger.info("Ego graph features computed for %d nodes", len(records))
    return pd.DataFrame.from_dict(records, orient="index")


def all_graph_features(G: nx.Graph, ego_radius: int = 1) -> pd.DataFrame:
    """
    Compute and concatenate all graph-theoretic node features.

    Parameters
    ----------
    G : nx.Graph
    ego_radius : int
        Hop radius for ego graph statistics.

    Returns
    -------
    pd.DataFrame
        Full feature matrix with one row per node.
    """
    df = pd.concat(
        [
            degree_features(G),
            clustering_features(G),
            ego_graph_features(G, radius=ego_radius),
        ],
        axis=1,
    )
    logger.info(
        "Graph features: %d features for %d nodes", df.shape[1], len(df)
    )
    return df
