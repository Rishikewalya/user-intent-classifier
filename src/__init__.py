# run in a notebook or scratch file
import pandas as pd
from datasets import load_dataset
df = load_dataset("aintropy-ai/video-mme-sample10")["test"].to_pandas()
for t in df.task_type.unique():
    print("\n=====", t)
    for q in df[df.task_type == t].question.head(8): print(" -", q)