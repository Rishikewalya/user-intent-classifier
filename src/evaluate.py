import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import json
import os

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score)

from src.config import CLASSES, DATA_DIR, MODEL_DIR, RESULTS_DIR
from src.metrics import (acc_vs_coverage, align, expected_cost,
                         latency_ms, predict_labels)
from src.models import MODELS

# Approximate on-disk size of the all-MiniLM-L6-v2 encoder (not stored in the .joblib).
ENCODER_MB = {"minilm_lr": 90}


def plot_confusion(cm, name):
    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    plt.yticks(range(len(CLASSES)), CLASSES)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("predicted")
    plt.ylabel("true")
    plt.title(name)
    plt.tight_layout()
    plt.savefig("%s/cm_%s.png" % (RESULTS_DIR, name))
    plt.close()


def calibration_table(proba, y_true, bins=(0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01)):
    """Average confidence vs actual accuracy per confidence bin."""
    conf, pred = proba.max(1), predict_labels(proba)
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        if m.any():
            rows.append({"bin": "%.1f-%.1f" % (lo, min(hi, 1.0)), "n": int(m.sum()),
                         "avg_conf": round(float(conf[m].mean()), 3),
                         "accuracy": round(float((pred[m] == y_true[m]).mean()), 3)})
    return pd.DataFrame(rows)


def main():
    os.makedirs(RESULTS_DIR, exist_ok=True)
    test = pd.read_csv(DATA_DIR + "/test_heldout.csv")
    X, y = test.question.values, test.label.values
    thresholds = json.load(open(MODEL_DIR + "/thresholds.json"))
    cv = pd.read_csv(RESULTS_DIR + "/cv_results.csv").set_index("model")

    rows = []
    for name in MODELS:
        path = "%s/%s.joblib" % (MODEL_DIR, name)
        if not os.path.exists(path) or name not in thresholds:
            print("SKIPPING %s (not trained)" % name)
            continue
        model = joblib.load(path)

        proba = align(model.predict_proba(X), model.classes_)
        pred = predict_labels(proba)

        proba = align(model.predict_proba(X), model.classes_)
        pred = predict_labels(proba)
        th = thresholds[name]
        _, cov, acc_cov = acc_vs_coverage(proba, y, [th])[0]
        p50, p95 = latency_ms(model, list(X))
        size_mb = os.path.getsize(path) / 1e6 + ENCODER_MB.get(name, 0)

        acc = accuracy_score(y, pred)
        rows.append({
            "model": name,
            "acc": acc,
            "macro_f1": f1_score(y, pred, average="macro"),
            "cost": expected_cost(y, pred),
            "cv_acc": cv.loc[name, "acc"],
            "gap_vs_cv": cv.loc[name, "acc"] - acc,   # large gap = learned dataset style
            "threshold": th,
            "coverage@th": cov,
            "acc@th": acc_cov,
            "p50_ms": p50,
            "p95_ms": p95,
            "size_mb": size_mb,
        })

        with open("%s/report_%s.txt" % (RESULTS_DIR, name), "w") as f:
            f.write(classification_report(y, pred, labels=CLASSES, zero_division=0))
        plot_confusion(confusion_matrix(y, pred, labels=CLASSES), name)
        pd.DataFrame(acc_vs_coverage(proba, y),
                     columns=["threshold", "coverage", "accuracy"]
                     ).to_csv("%s/coverage_%s.csv" % (RESULTS_DIR, name), index=False)
        calibration_table(proba, y).to_csv("%s/calibration_%s.csv" % (RESULTS_DIR, name),
                                           index=False)

    out = pd.DataFrame(rows).round(3)
    out.to_csv(RESULTS_DIR + "/heldout_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()