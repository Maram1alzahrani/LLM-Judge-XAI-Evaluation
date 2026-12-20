import numpy as np
import pandas as pd
import shap
from src.config import FEATURES, EXPL, VARIANTS, TOPK

# ----------------------------------------------------------------------------------------------
# Original SHAP computation (unchanged): produces shap_explanations.jsonl with the numerical
# values (C2) and the bulleted template text (C3).
# ----------------------------------------------------------------------------------------------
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
    print("Saved SHAP explanations:",len(out))
    build_variants(out,sample,write=True)
    return out

# ----------------------------------------------------------------------------------------------
# Revision additions (peer-review responses). These are computed ONLY from the saved SHAP values;
# no model, no SHAP recomputation, no retraining. They are written to a separate file so the
# original shap_explanations.jsonl (and the C1-C3 run fingerprint) is never modified.
# ----------------------------------------------------------------------------------------------
LABELS={"age":"Age","workclass":"Work class","marital-status":"Marital status","occupation":"Occupation",
        "relationship":"Relationship status","race":"Race","sex":"Sex","capital-gain":"Capital gain",
        "capital-loss":"Capital loss","hours-per-week":"Hours worked per week",
        "native-country":"Native country","education-num":"Years of education"}

def _fmt(v):
    if isinstance(v,(float,np.floating)) and float(v).is_integer(): return str(int(v))
    return str(v)

def _verb(v,plural=False):
    if plural: return "raise" if v>0 else "lower"
    return "raises" if v>0 else "lowers"

def _sentence(feature,value,v,first):
    label=LABELS.get(feature,feature)
    if abs(v)<0.005:
        return f"{label} ({value}) has no measurable effect on the score (0.00)."
    if first:
        return (f"The strongest contribution comes from {label.lower()} ({value}), "
                f"which {_verb(v)} the score by {abs(v):.2f}.")
    return f"{label} ({value}) {_verb(v)} the score by {abs(v):.2f}."

def natural_language(base,shown,values,remainder=None,n_rest=0):
    """Deterministic sentence-style rendering (no LLM). Carries exactly the same information as the
    numerical condition: the base value and every shown feature's value and signed 2-decimal attribution."""
    text=[f"The model starts from a baseline raw log-odds score of {base:.2f} for the >50K class; "
          "positive contributions raise the score for >50K and negative contributions lower it."]
    if remainder is not None:
        text.append(f"Only the {len(shown)} features with the largest absolute contributions are described individually.")
    text += [_sentence(f,values[f],v,i==0) for i,(f,v) in enumerate(shown.items())]
    if remainder is not None:
        if abs(remainder)<0.005:
            text.append(f"Together, the remaining {n_rest} features have no measurable effect on the score (0.00).")
        else:
            text.append(f"Together, the remaining {n_rest} features {_verb(remainder,True)} the score by {abs(remainder):.2f}.")
    return " ".join(text)

def build_variants(expl,sample,k=TOPK,write=False):
    srow=sample.set_index("case_id")
    recs=[]
    for _,r in expl.iterrows():
        case=srow.loc[r.case_id]
        shown=dict(r.shap_values)                    # already ordered by absolute SHAP value, rounded to 2 decimals
        full=dict(r.shap_values_full_precision)
        order=list(shown)
        values={f:_fmt(case[f]) for f in order}
        top,rest=order[:k],order[k:]
        remainder=round(sum(full[f] for f in rest),2)+0.0   # +0.0 turns -0.0 into 0.0
        base=float(r.base_value)
        top_shown={f:round(float(shown[f]),2) for f in top}   # clean 2-decimal values (avoids 0.6000000000000001)
        recs.append({"case_id":r.case_id,
                     "natural_language_explanation":natural_language(base,shown,values),
                     "shap_values_topk":top_shown,
                     "shap_remainder_topk":remainder,
                     "natural_language_explanation_topk":natural_language(base,top_shown,values,remainder,len(rest)),
                     "topk":k})
    out=pd.DataFrame(recs)
    if write:
        out.to_json(VARIANTS,orient="records",lines=True)
        print(f"Saved explanation variants (sentence-style text, top-{k}):",len(out))
    return out

def explain_variants(sample,k=TOPK):
    """Create the extra explanation formats from the ALREADY SAVED SHAP values. No retraining, no SHAP."""
    expl=pd.read_json(EXPL/"shap_explanations.jsonl",lines=True)
    return build_variants(expl,sample,k,write=True)

def load_explanations():
    """Original SHAP file merged with the variants file (if it exists)."""
    expl=pd.read_json(EXPL/"shap_explanations.jsonl",lines=True)
    if VARIANTS.exists():
        var=pd.read_json(VARIANTS,lines=True,precise_float=True)   # exact decimals (the original SHAP file is read as before)
        expl=expl.merge(var,on="case_id",how="left",validate="one_to_one")
    return expl
