"""
Graph construction from the filtered edge list.

The raw TwiBot-22 interaction graph (≈170M edges) has been pre-filtered
to a subgraph of ~19k users and ~27k edges. This module builds a NetworkX
graph from that filtered data and provides utilities for inspecting and
pruning the resulting structure.
"""

import logging

import networkx as nx
import pandas as pd

logger = logging.getLogger(__name__)


def build_graph(
    edges: pd.DataFrame,
    source_col: str = "u1",
    target_col: str = "u2",
) -> nx.Graph:
    """
    Construct an undirected graph from an edge list DataFrame.

    Parameters
    ----------
    edges : pd.DataFrame
        Edge list. Must contain `source_col` and `target_col`.
    source_col : str
        Column name for the source node.
    target_col : str
        Column name for the target node.

    Returns
    -------
    nx.Graph
    """
    G = nx.from_pandas_edgelist(edges, source=source_col, target=target_col)
    logger.info(
        "Graph built: %d nodes, %d edges",
        G.number_of_nodes(),
        G.number_of_edges(),
    )
    return G


def largest_connected_component(G: nx.Graph) -> nx.Graph:
    """
    Return the largest connected component as a new graph.

    Isolated nodes and small disconnected fragments are excluded.
    This is typically necessary before computing distance-based
    filtrations, since shortest paths are undefined across components.

    Parameters
    ----------
    G : nx.Graph

    Returns
    -------
    nx.Graph
        Subgraph induced by the largest component. Node and edge data
        are preserved; the result is a copy.
    """
    components = sorted(nx.connected_components(G), key=len, reverse=True)
    lcc = G.subgraph(components[0]).copy()
    logger.info(
        "Largest component: %d nodes (%.1f%%), %d edges",
        lcc.number_of_nodes(),
        100 * lcc.number_of_nodes() / G.number_of_nodes(),
        lcc.number_of_edges(),
    )
    return lcc


def graph_summary(G: nx.Graph) -> dict:
    """
    Return a dictionary of basic graph statistics.

    Includes node count, edge count, density, average degree,
    number of connected components, and average clustering coefficient.
    """
    degrees = [d for _, d in G.degree()]
    return {
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G),
        "avg_degree": sum(degrees) / len(degrees) if degrees else 0,
        "components": nx.number_connected_components(G),
        "avg_clustering": nx.average_clustering(G),
    }
