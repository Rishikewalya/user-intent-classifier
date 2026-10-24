import os
import pandas as pd
from datasets import load_dataset
from src.config import TASK_TO_CLASS, AMBIGUOUS, CLASSES

os.makedirs("data", exist_ok=True)

df = load_dataset("aintropy-ai/video-mme-sample10")["test"].to_pandas()
df = df[["video_id", "question", "task_type"]].copy()

# map task type -> class
df["label"] = df["task_type"].map(TASK_TO_CLASS)

# every task type must be either mapped or deliberately ambiguous
unmapped = set(df[df.label.isna()].task_type) - set(AMBIGUOUS)
assert not unmapped, "Unmapped task types: %s" % unmapped

df["ambiguous"] = df.task_type.isin(AMBIGUOUS)

# full copy, kept for the "limitations" analysis
df.rename(columns={"video_id": "group"}).to_csv("data/videomme_all.csv", index=False)

# training copy: ambiguous types removed
train_part = df[~df.ambiguous].rename(columns={"video_id": "group"}).copy()
train_part["source"] = "videomme"
train_part[["question", "label", "group", "source"]].to_csv("data/videomme_mapped.csv", index=False)

print("total rows:", len(df))
print("excluded as ambiguous:", int(df.ambiguous.sum()))
print("kept for training:", len(train_part))
print(train_part.label.value_counts())