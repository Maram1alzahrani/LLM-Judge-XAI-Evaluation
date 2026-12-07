import numpy as np
import pandas as pd
import shap
from src.config import FEATURES, EXPL

def _values(v):
    if isinstance(v,list): v=v[1] if len(v)>1 else v[0]
    v=np.asarray(v)
    return v[:,:,1] if v.ndim==3 else v

def explain(model,sample):
    prep,clf=model.named_steps["preprocess"],model.named_steps["model"]
    xt=prep.transform(sample[FEATURES])
    explainer=shap.TreeExplainer(clf,model_output="raw")
    vals=_values(explainer.shap_values(xt))
    base=float(np.asarray(explainer.expected_value).reshape(-1)[-1])
    records=[]
    for i,(_,case) in enumerate(sample.iterrows()):
        grouped={f:float(vals[i,j]) for j,f in enumerate(xt.columns) if f in FEATURES}
        raw=float(clf.predict(xt.iloc[[i]],raw_score=True)[0])
        recon=base+sum(grouped.values())
        if not np.isclose(recon,raw,atol=2e-3):
            raise ValueError(f"SHAP additivity failed for {case.case_id}: {recon} vs {raw}")
        ordered=sorted(grouped.items(),key=lambda kv:abs(kv[1]),reverse=True)
        presented={k:round(v,2) for k,v in ordered}
        lines=[f"Base value (raw log-odds): {base:.2f}.",
               "Positive contributions increase the model score for >50K; negative contributions decrease it."]
        lines += [f"- {f} = {case[f]}: {v:+.2f}." for f,v in ordered]
        records.append({"case_id":case.case_id,"base_value":base,
                        "shap_values":presented,
                        "shap_values_full_precision":{k:v for k,v in ordered},
                        "template_explanation":"\n".join(lines)})
    out=pd.DataFrame(records)
    out.to_json(EXPL/"shap_explanations.jsonl",orient="records",lines=True)
    print("Saved SHAP explanations:",len(out)); return out
