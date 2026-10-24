import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from src.config import CLASSES, DATA_DIR, MODEL_DIR, RESULTS_DIR
from src.metrics import align, predict_labels, expected_cost, pick_threshold
from src.models import MODELS
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

def main():
    df = pd.read_csv(DATA_DIR + "/train.csv")
    assert df.group.notna().all(), "Every row needs a group ID"
    X, y, g = df.question.values, df.label.values, df.group.astype(str).values

    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    rows, thresholds = [], {}

    for name, make in MODELS.items():
        oof = np.zeros((len(df), len(CLASSES)))     # out-of-fold probabilities
        fold_scores = []
        for tr, va in cv.split(X, y, g):
            m = make().fit(X[tr], y[tr])
            p = align(m.predict_proba(X[va]), m.classes_)
            oof[va] = p
            pred = predict_labels(p)
            fold_scores.append((accuracy_score(y[va], pred),
                                f1_score(y[va], pred, average="macro"),
                                expected_cost(y[va], pred)))
        s = np.array(fold_scores)
        thresholds[name] = pick_threshold(oof, y)
        rows.append({"model": name,
                     "acc": round(s[:, 0].mean(), 3), "acc_std": round(s[:, 0].std(), 3),
                     "macro_f1": round(s[:, 1].mean(), 3), "f1_std": round(s[:, 1].std(), 3),
                     "cost": round(s[:, 2].mean(), 3), "cost_std": round(s[:, 2].std(), 3),
                     "threshold": thresholds[name]})
        print(rows[-1])
        joblib.dump(make().fit(X, y), "%s/%s.joblib" % (MODEL_DIR, name))

    pd.DataFrame(rows).to_csv(RESULTS_DIR + "/cv_results.csv", index=False)
    json.dump(thresholds, open(MODEL_DIR + "/thresholds.json", "w"))
    print("\nSaved models/, thresholds.json and results/cv_results.csv")

if __name__ == "__main__":
    main()