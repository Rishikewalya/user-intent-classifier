import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import argparse
import json
import os
import sys

# Make `src.*` imports work when run as `python src/main.py` from the repo root.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)   # all data/model paths are relative to the repo root

DEMO_QUERIES = [
    "Summarize this podcast episode",
    "What does the sign behind the speaker say?",
    "How many times does the player die in the first level?",
    "Which meeting recordings mention the product launch?",
    "tl;dr of this lecture",
]


def cmd_data(_):
    from src import build_dataset, merge
    build_dataset.main()
    merge.main()


def cmd_train(_):
    from src import train
    train.main()


def cmd_evaluate(_):
    from src import evaluate
    evaluate.main()


def cmd_demo(args):
    import joblib
    from src.config import CLASSES, MODEL_DIR
    from src.metrics import align

    thresholds = json.load(open(MODEL_DIR + "/thresholds.json"))
    model = joblib.load("%s/%s.joblib" % (MODEL_DIR, args.model))
    th = thresholds[args.model]
    print("model=%s  threshold=%.3f" % (args.model, th))
    for q in DEMO_QUERIES:
        p = align(model.predict_proba([q]), model.classes_)[0]
        i = int(p.argmax())
        route = CLASSES[i] if p[i] >= th else "fallback"
        print("%-60s -> %-12s (conf %.2f, route=%s)" % (q, CLASSES[i], p[i], route))


def main():
    ap = argparse.ArgumentParser(description="Video query intent router (Task 2).")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("data", help="build and merge the datasets").set_defaults(fn=cmd_data)
    sub.add_parser("train", help="grouped-CV training, saves models").set_defaults(fn=cmd_train)
    sub.add_parser("evaluate", help="held-out evaluation").set_defaults(fn=cmd_evaluate)
    d = sub.add_parser("demo", help="classify a few sample queries")
    d.add_argument("--model", default="tfidf_clean_cues_lr")
    d.set_defaults(fn=cmd_demo)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()