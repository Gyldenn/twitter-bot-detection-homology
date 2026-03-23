"""
Bot detection on Twitter social networks using persistent homology.

Modules
-------
data_loader      : load edges, labels, and user profile features
graph_builder    : construct and filter the interaction graph
node_features    : graph-theoretic per-node features
homology_features: Vietoris-Rips persistent homology on ego graphs
pipeline         : end-to-end training and evaluation
"""
