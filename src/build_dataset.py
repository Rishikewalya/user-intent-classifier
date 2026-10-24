# src/build_dataset.py
import os
import pandas as pd
from datasets import load_dataset
from src.config import TASK_TO_CLASS, AMBIGUOUS, DATA_DIR

def main():
    if (os.path.exists(DATA_DIR + "/videomme_mapped.csv")
            and os.path.exists(DATA_DIR + "/videomme_all.csv")):
        print("VideoMME CSVs already present, skipping download.")
        return
    os.makedirs(DATA_DIR, exist_ok=True)
    df = load_dataset("aintropy-ai/video-mme-sample10")["test"].to_pandas()
    df = df[["video_id", "question", "task_type"]].copy()
    df["label"] = df["task_type"].map(TASK_TO_CLASS)

    unmapped = set(df[df.label.isna()].task_type) - set(AMBIGUOUS)
    assert not unmapped, "Unmapped task types: %s" % unmapped

    df["ambiguous"] = df.task_type.isin(AMBIGUOUS)
    df.rename(columns={"video_id": "group"}).to_csv(DATA_DIR + "/videomme_all.csv", index=False)

    keep = df[~df.ambiguous].rename(columns={"video_id": "group"}).copy()
    keep["source"] = "videomme"
    keep[["question", "label", "group", "source"]].to_csv(DATA_DIR + "/videomme_mapped.csv", index=False)
    print(keep.label.value_counts())

if __name__ == "__main__":
    main()