"""
End-to-end training and evaluation pipeline.

Assembles the three feature sources (graph-theoretic node features,
persistent homology features, and user profile features) into a single
feature matrix, then trains and evaluates a Random Forest classifier
using stratified k-fold cross-validation.

Typical usage
-------------
    from src.pipeline import run

    results, importances = run(
        edge_path="datos/edge_filtrado.csv",
        label_path="datos/label_filtrado_final.csv",
        user_path="datos/users_filtrados_por_edge.json",
    )
    print(results)
"""

import logging
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data_loader import load_all
from .graph_builder import build_graph
from .homology_features import compute_homology_features
from .node_features import all_graph_features

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Feature assembly
# ---------------------------------------------------------------------------


def build_feature_matrix(
    graph_feats: pd.DataFrame,
    homology_feats: pd.DataFrame,
    profile_feats: pd.DataFrame,
    labels: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Align all feature sources on labeled nodes and return arrays ready
    for scikit-learn.

    Only nodes present in *all* feature DataFrames *and* in the label set
    are included. The join is performed on the DataFrame index, which must
    match the user ID format used throughout the pipeline.

    Parameters
    ----------
    graph_feats : pd.DataFrame
        Output of :func:`~src.node_features.all_graph_features`.
    homology_feats : pd.DataFrame
        Output of :func:`~src.homology_features.compute_homology_features`.
    profile_feats : pd.DataFrame
        Output of :func:`~src.data_loader.load_user_features`.
    labels : pd.DataFrame
        Columns ['id', 'label'].

    Returns
    -------
    X : np.ndarray of shape (n_samples, n_features)
    y : np.ndarray of shape (n_samples,)
    feature_names : list of str
    """
    label_index = labels.set_index("id")["label"]

    combined = pd.concat(
        [graph_feats, homology_feats, profile_feats],
        axis=1,
        join="inner",
    )
    combined = combined.loc[combined.index.isin(label_index.index)]
    y = label_index.reindex(combined.index).values

    X = combined.values.astype(float)
    feature_names = list(combined.columns)

    logger.info(
        "Feature matrix: %d samples × %d features | bots: %d, humans: %d",
        X.shape[0],
        X.shape[1],
        (y == 1).sum(),
        (y == 0).sum(),
    )
    return X, y, feature_names


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def cross_validate_classifier(
    X: np.ndarray,
    y: np.ndarray,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Evaluate the bot detector with stratified k-fold cross-validation.

    The classifier is a Random Forest with balanced class weights to
    compensate for the label imbalance (≈33% bots). Features are
    standardized inside the pipeline to prevent data leakage.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    n_splits : int
        Number of cross-validation folds.
    random_state : int

    Returns
    -------
    pd.DataFrame
        Index: metric name. Columns: mean, std.
    """
    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    max_depth=15,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scoring = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    logger.info("Running %d-fold cross-validation ...", n_splits)
    cv_results = cross_validate(clf, X, y, cv=cv, scoring=scoring)

    rows = [
        {
            "metric": m,
            "mean": cv_results[f"test_{m}"].mean(),
            "std": cv_results[f"test_{m}"].std(),
        }
        for m in scoring
    ]
    return pd.DataFrame(rows).set_index("metric")


def feature_importances(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    random_state: int = 42,
) -> pd.Series:
    """
    Fit a single Random Forest on the full dataset and return
    mean decrease in impurity importances, sorted descending.

    Parameters
    ----------
    X : np.ndarray
    y : np.ndarray
    feature_names : list of str
    random_state : int

    Returns
    -------
    pd.Series
        Importances indexed by feature name.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(X_scaled, y)

    return (
        pd.Series(rf.feature_importances_, index=feature_names)
        .sort_values(ascending=False)
    )


# ---------------------------------------------------------------------------
# High-level entry point
# ---------------------------------------------------------------------------


def run(
    edge_path: str | Path,
    label_path: str | Path,
    user_path: str | Path,
    ego_radius: int = 1,
    max_homology_dim: int = 1,
    n_cv_splits: int = 5,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Full pipeline: load data → build graph → extract features → evaluate.

    Parameters
    ----------
    edge_path : path to edge_filtrado.csv
    label_path : path to label_filtrado_final.csv
    user_path : path to users_filtrados_por_edge.json
    ego_radius : hop radius for ego graph features and homology
    max_homology_dim : maximum homology dimension (1 = loops)
    n_cv_splits : number of cross-validation folds
    random_state : global random seed

    Returns
    -------
    results : pd.DataFrame
        Cross-validation metrics (mean ± std).
    importances : pd.Series
        Feature importances from a full-data fit.
    """
    edges, labels, profile_feats = load_all(edge_path, label_path, user_path)

    G = build_graph(edges)

    graph_feats = all_graph_features(G, ego_radius=ego_radius)
    hom_feats = compute_homology_features(G, ego_radius=ego_radius, max_dim=max_homology_dim)

    X, y, feat_names = build_feature_matrix(graph_feats, hom_feats, profile_feats, labels)

    results = cross_validate_classifier(X, y, n_splits=n_cv_splits, random_state=random_state)
    importances = feature_importances(X, y, feat_names, random_state=random_state)

    return results, importances
