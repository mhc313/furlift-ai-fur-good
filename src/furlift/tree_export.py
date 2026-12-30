"""Compact JSON exporter and exact path-attribution evaluator for LightGBM models.

Exports LightGBM boosters into zero-dependency JSON decision trees with internal node
values preserved, enabling exact Saabas path-based local feature attributions and
< 1e-5 numerical parity between Python and pure browser JavaScript.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def _compact_tree_node(node: Dict[str, Any]) -> Dict[str, Any]:
    if "leaf_value" in node:
        return {"v": round(float(node["leaf_value"]), 6)}
    return {
        "f": int(node["split_feature"]),
        "t": round(float(node["threshold"]), 6),
        "v": round(float(node.get("internal_value", 0.0)), 6),
        "l": _compact_tree_node(node["left_child"]),
        "r": _compact_tree_node(node["right_child"]),
    }


def export_lgbm_model(
    model: Any,
    feature_names: Sequence[str],
    task: str,
    platt_a: float = 1.0,
    platt_b: float = 0.0,
    clip_min: Optional[float] = None,
    clip_max: Optional[float] = None,
    feature_quantiles: Optional[Dict[str, Dict[str, float]]] = None,
) -> Dict[str, Any]:
    """Serialize a fitted LGBMClassifier or LGBMRegressor to a compact JSON dict."""
    dump = model.booster_.dump_model()
    trees = [_compact_tree_node(t["tree_structure"]) for t in dump["tree_info"]]
    payload: Dict[str, Any] = {
        "task": task,
        "feature_names": list(feature_names),
        "n_trees": len(trees),
        "trees": trees,
    }
    if task == "binary":
        payload["platt_a"] = round(float(platt_a), 6)
        payload["platt_b"] = round(float(platt_b), 6)
    if clip_min is not None:
        payload["clip_min"] = float(clip_min)
    if clip_max is not None:
        payload["clip_max"] = float(clip_max)
    if feature_quantiles is not None:
        payload["feature_quantiles"] = feature_quantiles
    return payload


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def predict_exported_row(
    exported: Dict[str, Any],
    row: Sequence[float],
) -> Tuple[float, float, Dict[str, float]]:
    """Predict on a single feature vector and compute exact additive path attributions.

    Returns:
        prediction: calibrated probability (binary) or clipped score (regression)
        raw_margin: sum of leaf values across trees
        contributions: per-feature exact path delta summing to (raw_margin - base_value)
    """
    feature_names: List[str] = exported["feature_names"]
    contribs: Dict[str, float] = {name: 0.0 for name in feature_names}
    raw_margin = 0.0

    for tree in exported["trees"]:
        node = tree
        while "f" in node:
            feat_idx = node["f"]
            val = float(row[feat_idx])
            nxt = node["l"] if val <= node["t"] else node["r"]
            delta = float(nxt["v"]) - float(node["v"])
            contribs[feature_names[feat_idx]] += delta
            node = nxt
        raw_margin += float(node["v"])

    if exported["task"] == "binary":
        a = float(exported.get("platt_a", 1.0))
        b = float(exported.get("platt_b", 0.0))
        pred = _sigmoid(a * raw_margin + b)
    else:
        pred = raw_margin
        if "clip_min" in exported:
            pred = max(float(exported["clip_min"]), pred)
        if "clip_max" in exported:
            pred = min(float(exported["clip_max"]), pred)

    return float(pred), float(raw_margin), contribs


def predict_exported_matrix(exported: Dict[str, Any], X: np.ndarray) -> np.ndarray:
    """Batch prediction helper for verification and cross-language parity tests."""
    preds = np.empty(X.shape[0], dtype=np.float64)
    for i in range(X.shape[0]):
        preds[i], _, _ = predict_exported_row(exported, X[i])
    return preds
