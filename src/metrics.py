import time
import numpy as np
from src.config import CLASSES, COST

def align(proba, model_classes):
    """Reorder probability columns into CLASSES order (sklearn sorts alphabetically)."""
    out = np.zeros((proba.shape[0], len(CLASSES)))
    for j, c in enumerate(model_classes):
        out[:, CLASSES.index(c)] = proba[:, j]
    return out

def predict_labels(proba):
    return np.array(CLASSES)[proba.argmax(1)]

def expected_cost(y_true, y_pred):
    idx = {c: i for i, c in enumerate(CLASSES)}
    return float(np.mean([COST[idx[t]][idx[p]] for t, p in zip(y_true, y_pred)]))

def acc_vs_coverage(proba, y_true, thresholds=None):
    """For each confidence threshold: (threshold, coverage, accuracy on covered queries)."""
    if thresholds is None:
        thresholds = np.linspace(0.3, 0.95, 27)
    conf, pred = proba.max(1), predict_labels(proba)
    rows = []
    for th in thresholds:
        m = conf >= th
        acc = float((pred[m] == y_true[m]).mean()) if m.any() else float("nan")
        rows.append((float(th), float(m.mean()), acc))
    return rows

def pick_threshold(proba, y_true, target_acc=0.90, min_cov=0.5):
    """Lowest threshold meeting the accuracy target while keeping enough coverage.
    Chosen on cross-validation predictions only, never on the held-out set."""
    for th, cov, acc in acc_vs_coverage(proba, y_true):
        if cov >= min_cov and acc >= target_acc:
            return th
    return 0.5

def latency_ms(model, queries, n=300):
    """p50 and p95 single-query latency in milliseconds."""
    qs = (list(queries) * (n // len(queries) + 1))[:n]
    model.predict_proba([qs[0]])            # warm-up (loads encoder, etc.)
    times = []
    for q in qs:
        t = time.perf_counter()
        model.predict_proba([q])
        times.append((time.perf_counter() - t) * 1000)
    return float(np.percentile(times, 50)), float(np.percentile(times, 95)) 