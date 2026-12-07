import pandas as pd
from src.config import DATA, PREP, COLS, FEATURES, TARGET

TRAIN_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data"
TEST_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test"

def prepare():
    tr = DATA / "adult.data"
    te = DATA / "adult.test"
    if not tr.exists():
        pd.read_csv(TRAIN_URL, header=None, names=COLS, skipinitialspace=True,
                    na_values="?", comment="|").to_csv(tr, index=False)
    if not te.exists():
        pd.read_csv(TEST_URL, header=None, names=COLS, skipinitialspace=True,
                    na_values="?", comment="|", skiprows=1).to_csv(te, index=False)

    def clean(path):
        d = pd.read_csv(path)
        for c in d.select_dtypes(include="object").columns:
            d[c] = d[c].astype("string").str.strip().replace({"?": pd.NA, "": pd.NA})
        d[TARGET] = d[TARGET].astype("string").str.strip().str.rstrip(".")
        d[TARGET] = d[TARGET].map({"<=50K": 0, ">50K": 1})
        for c in d.select_dtypes(include="number").columns:
            d[c] = pd.to_numeric(d[c], errors="coerce")
        if d[TARGET].isna().any():
            raise ValueError("Unexpected income labels; inspect the downloaded source files.")
        return d[FEATURES + [TARGET]]

    train, test = clean(tr), clean(te)
    train.to_csv(PREP / "train.csv", index=False)
    test.to_csv(PREP / "test.csv", index=False)
    print("Prepared:", train.shape, test.shape)
    return train, test
