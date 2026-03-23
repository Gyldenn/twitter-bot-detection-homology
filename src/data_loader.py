"""
Data loading and preprocessing for the Twitter bot detection pipeline.

All three data sources (edge list, labels, user profiles) share the same
user ID format ("u<numeric_id>") and are loaded into pandas DataFrames
for downstream processing.
"""

import json
import logging
from pathlib import Path
from typing import Tuple

import pandas as pd

logger = logging.getLogger(__name__)


def load_edges(path: str | Path) -> pd.DataFrame:
    """
    Load the undirected edge list.

    Parameters
    ----------
    path : str or Path
        CSV file with columns ['u1', 'u2']. Each row represents an
        undirected social link between two users.

    Returns
    -------
    pd.DataFrame
        Edge list with string-typed node ID columns.
    """
    df = pd.read_csv(path, dtype=str)
    # Drop self-loops and duplicate edges
    df = df[df["u1"] != df["u2"]].drop_duplicates()
    logger.info("Loaded %d edges from %s", len(df), path)
    return df


def load_labels(path: str | Path) -> pd.DataFrame:
    """
    Load ground-truth user labels.

    Parameters
    ----------
    path : str or Path
        CSV file with columns ['id', 'label'] where label is the
        string 'bot' or 'human'.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['id', 'label'] where label is
        encoded as 1 (bot) or 0 (human).
    """
    df = pd.read_csv(path, dtype={"id": str})

    if not pd.api.types.is_numeric_dtype(df["label"]):
        df["label"] = (df["label"].str.strip().str.lower() == "bot").astype(int)

    n_bots = df["label"].sum()
    n_humans = len(df) - n_bots
    logger.info(
        "Loaded %d labels — bots: %d (%.1f%%), humans: %d (%.1f%%)",
        len(df),
        n_bots,
        100 * n_bots / len(df),
        n_humans,
        100 * n_humans / len(df),
    )
    return df


def load_user_features(path: str | Path) -> pd.DataFrame:
    """
    Load user profile features from JSON.

    Each record is expected to have an 'id' field and a 'public_metrics'
    sub-dict with follower/following/tweet/listed counts, plus a boolean
    'verified' field.

    Parameters
    ----------
    path : str or Path
        JSON file — either a top-level array or newline-delimited JSON.

    Returns
    -------
    pd.DataFrame
        Feature matrix indexed by user ID with columns:
        followers_count, following_count, tweet_count, listed_count, verified.
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    records = []
    for user in raw:
        metrics = user.get("public_metrics", {})
        records.append(
            {
                "id": user["id"],
                "followers_count": metrics.get("followers_count", 0),
                "following_count": metrics.get("following_count", 0),
                "tweet_count": metrics.get("tweet_count", 0),
                "listed_count": metrics.get("listed_count", 0),
                "verified": int(user.get("verified", False)),
            }
        )

    df = pd.DataFrame(records).set_index("id")
    logger.info("Loaded profile features for %d users", len(df))
    return df


def load_all(
    edge_path: str | Path,
    label_path: str | Path,
    user_path: str | Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Convenience wrapper to load all data sources in one call.

    Returns
    -------
    edges : pd.DataFrame
    labels : pd.DataFrame
    user_features : pd.DataFrame
    """
    return (
        load_edges(edge_path),
        load_labels(label_path),
        load_user_features(user_path),
    )
