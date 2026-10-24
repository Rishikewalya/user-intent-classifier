import pandas as pd
from src.config import DATA_DIR, CLASSES

def main():
    a = pd.read_csv(DATA_DIR + "/videomme_mapped.csv")
    b = pd.read_csv(DATA_DIR + "/custom_train.csv")
    train = pd.concat([a, b], ignore_index=True).drop_duplicates(subset="question")
    test = pd.read_csv(DATA_DIR + "/test_heldout.csv")
    assert set(train.label) <= set(CLASSES) and set(test.label) <= set(CLASSES)
    assert not set(train.question) & set(test.question), "Test question leaked into train!"
    assert not set(train.group.astype(str)) & set(test.group.astype(str)), "Group overlap"
    train.to_csv(DATA_DIR + "/train.csv", index=False)
    print(train.label.value_counts(), "\nheld-out:", len(test))

if __name__ == "__main__":
    main()