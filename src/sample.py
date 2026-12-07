import numpy as np
import pandas as pd
from src.config import EVAL, SEED

def _allocate(group, n):
    counts = group.prediction.value_counts().to_dict()
    total = sum(counts.values())
    raw = {k:n*v/total for k,v in counts.items()}
    alloc = {k:int(np.floor(v)) for k,v in raw.items()}
    for k in sorted(raw, key=lambda x: raw[x]-alloc[x], reverse=True)[:n-sum(alloc.values())]:
        alloc[k] += 1
    return alloc

def sample_cases(preds, n_correct=300, n_incorrect=300):
    rng = np.random.default_rng(SEED)
    pieces = []
    for correct, n in [(1,n_correct),(0,n_incorrect)]:
        g = preds[preds.is_correct == correct]
        if len(g) < n:
            raise ValueError(f"Only {len(g)} rows available for correctness={correct}; requested {n}.")
        for cls, count in _allocate(g,n).items():
            s = g[g.prediction == cls]
            if count:
                idx = rng.choice(s.index.to_numpy(), count, replace=False)
                pieces.append(preds.loc[idx])
    out = pd.concat(pieces).sample(frac=1, random_state=SEED).reset_index(drop=True)
    out.insert(0,"case_id",[f"case_{i:04d}" for i in range(len(out))])
    out.to_csv(EVAL / "evaluation_sample.csv", index=False)
    print(out.groupby(["is_correct","prediction"]).size())
    return out
