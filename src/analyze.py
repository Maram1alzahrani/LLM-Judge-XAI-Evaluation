import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix,precision_score,recall_score,f1_score,balanced_accuracy_score,accuracy_score
from src.config import RESULTS

def _holm(values):
    p=np.asarray(values,float); order=np.argsort(p); out=np.empty(len(p)); running=0.
    for rank,i in enumerate(order):
        running=max(running,min(1.,(len(p)-rank)*p[i])); out[i]=running
    return out

def _metrics(y,p):
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    return {"precision":precision_score(y,p,zero_division=0),
            "recall":recall_score(y,p,zero_division=0),
            "specificity":tn/(tn+fp) if tn+fp else 0.,
            "f1":f1_score(y,p,zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(y,p),
            "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}

def _mcnemar(g,a,b,outcome):
    w=g.pivot(index="case_id",columns="condition",values=outcome).dropna(subset=[a,b])
    x=w[a].astype(int).to_numpy(); y=w[b].astype(int).to_numpy()
    n10=int(((x==1)&(y==0)).sum()); n01=int(((x==0)&(y==1)).sum())
    pv=binomtest(min(n10,n01),n10+n01,.5).pvalue if n10+n01 else 1.
    return {"n_paired":len(w),"a_better":n10,"b_better":n01,"p_value":pv}

def _fast(yt,yp,metric):
    """Same value as sklearn's recall / balanced accuracy, computed directly (the bootstrap runs 10,000x)."""
    pos=yt==1; neg=~pos
    tp=int((yp[pos]==1).sum()); fn=int(pos.sum())-tp
    tn=int((yp[neg]==0).sum()); fp=int(neg.sum())-tn
    rec=tp/(tp+fn) if tp+fn else 0.
    spec=tn/(tn+fp) if tn+fp else 0.
    return rec if metric=="recall" else (rec+spec)/2

def _bootstrap(g,a,b,metric,n=10000,seed=42):
    wide=g.pivot(index="case_id",columns="condition",values="y_pred")
    truth=g.drop_duplicates("case_id").set_index("case_id").y_true
    ids=wide.dropna(subset=[a,b]).index; wide=wide.loc[ids]; truth=truth.loc[ids]
    t=truth.to_numpy().astype(int); pa=wide[a].to_numpy().astype(int); pb=wide[b].to_numpy().astype(int)
    strata=[np.flatnonzero(t==v) for v in (0,1)]
    rng=np.random.default_rng(seed); diffs=[]
    for _ in range(n):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata if len(s)])
        diffs.append(_fast(t[ix],pa[ix],metric)-_fast(t[ix],pb[ix],metric))
    return np.quantile(diffs,[.025,.975]).tolist()

def _prep(majority,sample):
    d=majority.merge(sample[["case_id","is_correct"]],on="case_id",validate="many_to_one")
    d["y_true"]=(1-d.is_correct).astype(int)
    d=d[d.majority_judgment.isin(["correct","incorrect"])].copy()
    d["y_pred"]=(d.majority_judgment=="incorrect").astype(int)
    d["accepted"]=(d.majority_judgment=="correct").astype(int)
    d["judgment_correct"]=(d.y_pred==d.y_true).astype(int)
    d["detects_error"]=d.y_pred
    d["accepts_correct"]=d.accepted
    return d

_OUTCOME={"all":"judgment_correct","errors":"detects_error","correct":"accepts_correct"}
_SUBSET={"all":None,"errors":1,"correct":0}

def _subset(d,name):
    return d if _SUBSET[name] is None else d[d.y_true==_SUBSET[name]]

# Hypotheses/secondary tests exactly as in the paper (C1-C3). Do not change: they define the primary and
# secondary Holm families that the paper reports.
PAPER_SPECS=[
  ("C2","C1","primary_H1_C2_vs_C1","all","primary"),
  ("C3","C2","primary_H2_C3_vs_C2","all","primary"),
  ("C3","C1","secondary_C3_vs_C1_all","all","secondary"),
  ("C2","C1","secondary_C2_vs_C1_errors","errors","secondary"),
  ("C3","C2","secondary_C3_vs_C2_errors","errors","secondary"),
  ("C3","C1","secondary_C3_vs_C1_errors","errors","secondary"),
  ("C2","C1","secondary_C2_vs_C1_correct","correct","secondary"),
  ("C3","C2","secondary_C3_vs_C2_correct","correct","secondary"),
  ("C3","C1","secondary_C3_vs_C1_correct","correct","secondary")]

# Revision experiments: reported as EXPLORATORY with their own Holm family, so that adding them does not
# change the adjusted p-values of the primary/secondary families above.
EXPLORATORY_PAIRS=[
  ("C4","C2","natural-language sentences vs numerical SHAP"),
  ("C4","C3","natural-language sentences vs bulleted template text"),
  ("C4","C1","natural-language sentences vs prediction only"),
  ("C5","C1","adding the classifier probability to prediction-only"),
  ("C6","C2","adding the classifier probability to numerical SHAP"),
  ("C6","C5","adding numerical SHAP when the probability is already given"),
  ("C7","C2","top-k vs all-feature numerical SHAP"),
  ("C8","C4","top-k vs all-feature natural-language SHAP")]
CI_PAIRS=[("C2","C1","H1_C2_minus_C1"),("C3","C2","H2_C3_minus_C2"),("C3","C1","C3_minus_C1")]+\
         [(a,b,f"{a}_minus_{b}") for a,b,_ in EXPLORATORY_PAIRS]

def validity_report(calls,majority):
    """Invalid outputs, ties, retries and unanimity per condition (answers: how stable/valid were the judgments?)."""
    rows=[]
    has_att="attempts" in calls.columns and calls.attempts.notna().any()
    for cond,g in calls.groupby("condition"):
        m=majority[majority.condition==cond]
        rows.append({"condition":cond,"n_instances":int(m.case_id.nunique()),"n_calls":len(g),
            "valid_calls":int(g.valid.sum()),"invalid_calls":int((g.valid==0).sum()),
            "invalid_instances":int((m.majority_judgment=="invalid").sum()),
            "tied_instances":int((m.majority_judgment=="tie").sum()),
            "excluded_from_metrics":int((~m.majority_judgment.isin(["correct","incorrect"])).sum()),
            "unanimity_rate":float(m.unanimous.mean()),
            "instances_with_split_votes":int(((m.valid_repeats>=2)&(m.unanimous==0)).sum()),
            "calls_needing_retry":int((g.attempts>1).sum()) if has_att and g.attempts.notna().any() else np.nan,
            "mean_attempts_per_call":float(g.attempts.mean()) if has_att and g.attempts.notna().any() else np.nan})
    return pd.DataFrame(rows)

def compare_cot_vs_direct(d_cot,d_direct):
    """Paired McNemar: chain-of-thought vs direct answer, same condition, same cases."""
    cond=sorted(set(d_cot.condition)&set(d_direct.condition))
    both=pd.concat([d_cot.assign(condition=d_cot.condition+"_cot"),d_direct])
    rows=[]
    for c in cond:
        gd=both[both.condition==c]; gc=both[both.condition==c+"_cot"]
        md=_metrics(gd.sort_values("case_id").y_true.to_numpy(),gd.sort_values("case_id").y_pred.to_numpy())
        mc=_metrics(gc.sort_values("case_id").y_true.to_numpy(),gc.sort_values("case_id").y_pred.to_numpy())
        for sub in ("all","errors","correct"):
            r=_mcnemar(_subset(both,sub),c+"_cot",c,_OUTCOME[sub])
            rows.append({"condition":c,"subset":sub,"outcome":_OUTCOME[sub],"cot_better":r["a_better"],
                         "direct_better":r["b_better"],"n_paired":r["n_paired"],"p_value":r["p_value"],
                         # overall (all-case) metrics, repeated on each row for convenience
                         "balanced_accuracy_cot":mc["balanced_accuracy"],"balanced_accuracy_direct":md["balanced_accuracy"],
                         "recall_cot":mc["recall"],"recall_direct":md["recall"],
                         "specificity_cot":mc["specificity"],"specificity_direct":md["specificity"]})
    t=pd.DataFrame(rows)
    if len(t): t["holm_adjusted_p"]=_holm(t.p_value.to_numpy())
    return t

def analyze(sample,majority,full_test,calls=None,suffix="",exploratory=True):
    """suffix="" -> direct-answer results; suffix="_cot" -> chain-of-thought ablation results;
    any other suffix (e.g. "_paper") -> direct-answer layout written to differently named files."""
    d=_prep(majority,sample)
    if d.empty: raise SystemExit("No valid majority judgments to analyze (check judge_majority%s.csv)."%suffix)
    present=set(d.condition)
    prevalence=float(1-full_test.is_correct.mean()); rows=[]
    for cond,g in d.groupby("condition"):
        m=_metrics(g.y_true.to_numpy(),g.y_pred.to_numpy())
        den=m["recall"]*prevalence+(1-m["specificity"])*(1-prevalence)
        rows.append({"condition":cond,"n":len(g),"precision_balanced_sample":m["precision"],
                     "adjusted_precision_natural_prevalence":m["recall"]*prevalence/den if den else np.nan,**m})
    pd.DataFrame(rows).to_csv(RESULTS/f"metrics{suffix}.csv",index=False)
    d.groupby(["condition","y_true"]).accepted.mean().reset_index().to_csv(RESULTS/f"acceptance_rates{suffix}.csv",index=False)

    specs=[(a,b,label,sub,fam) for a,b,label,sub,fam in PAPER_SPECS if a in present and b in present]
    for a,b,desc in (EXPLORATORY_PAIRS if exploratory else []):
        if a in present and b in present:
            for sub in ("all","errors","correct"):
                specs.append((a,b,f"exploratory_{a}_vs_{b}_{sub}",sub,"exploratory"))
    tests=[]
    for a,b,label,sub,fam in specs:
        tests.append({"family":fam,"comparison":label,"condition_a":a,"condition_b":b,"subset":sub,
                      **_mcnemar(_subset(d,sub),a,b,_OUTCOME[sub])})
    t=pd.DataFrame(tests)
    if len(t):
        t["holm_adjusted_p"]=np.nan
        for fam,idx in t.groupby("family").groups.items():
            t.loc[idx,"holm_adjusted_p"]=_holm(t.loc[idx,"p_value"].to_numpy())
    t.to_csv(RESULTS/f"paired_tests{suffix}.csv",index=False)

    cis=[]
    for a,b,label in (CI_PAIRS if exploratory else CI_PAIRS[:3]):
        if a in present and b in present:
            for metric in ["balanced_accuracy","recall"]:
                lo,hi=_bootstrap(d,a,b,metric,10000,42)
                cis.append({"comparison":label,"metric":metric,"ci_95_lower":lo,"ci_95_upper":hi,"n_bootstrap":10000})
    pd.DataFrame(cis).to_csv(RESULTS/f"paired_bootstrap_ci{suffix}.csv",index=False)

    if calls is not None and len(calls):
        validity_report(calls,majority).to_csv(RESULTS/f"validity{suffix}.csv",index=False)

    if suffix!="_cot":
        # LLM-only classification is scored against income labels, not classifier correctness.
        lp=RESULTS/"llm_only.csv"
        if lp.exists():
            llm=pd.read_csv(lp).merge(sample[["case_id","income"]],on="case_id")
            llm=llm[llm.prediction.isin([0,1])]
            if len(llm):
                y=llm.income.astype(int); p=llm.prediction.astype(int)
                (RESULTS/"llm_only_metrics.json").write_text(json.dumps({
                  "n_valid":len(llm),"accuracy":accuracy_score(y,p),
                  "f1":f1_score(y,p,zero_division=0),
                  "balanced_accuracy":balanced_accuracy_score(y,p)},indent=2))
        cp=RESULTS/"confidence_baseline.csv"
        if cp.exists():
            c=pd.read_csv(cp).merge(sample[["case_id","is_correct"]],on="case_id",suffixes=("","_sample"))
            y=(1-c.is_correct_sample).astype(int).to_numpy(); p=c.flagged_incorrect.astype(int).to_numpy()
            cm=_metrics(y,p)
            (RESULTS/"confidence_baseline_evaluation_metrics.json").write_text(json.dumps({"n":len(c),**cm},indent=2))
            # One table putting the probability-based baseline next to every LLM condition, and saying who saw the probability.
            summ=[{"method":"classifier-confidence baseline","uses_probability":True,"balanced_accuracy":cm["balanced_accuracy"],
                   "recall":cm["recall"],"specificity":cm["specificity"],"precision_balanced_sample":cm["precision"]}]
            for r in rows:
                summ.append({"method":r["condition"],"uses_probability":r["condition"] in ("C5","C6"),
                             "balanced_accuracy":r["balanced_accuracy"],"recall":r["recall"],
                             "specificity":r["specificity"],"precision_balanced_sample":r["precision"]})
            pd.DataFrame(summ).to_csv(RESULTS/f"summary_vs_confidence_baseline{suffix}.csv",index=False)
    else:
        dp=RESULTS/"judge_majority.csv"
        if dp.exists():
            cmp=compare_cot_vs_direct(d,_prep(pd.read_csv(dp),sample))
            cmp.to_csv(RESULTS/"cot_vs_direct.csv",index=False)
    print(pd.read_csv(RESULTS/f"metrics{suffix}.csv"))
    return pd.read_csv(RESULTS/f"metrics{suffix}.csv"),t


def analyze_paper(sample,majority,full_test,calls=None,nl="C4"):
    """Paper layout when the sentence-style condition REPLACES the bulleted one:
    keeps C1, C2 and `nl` (default C4), relabels `nl` as "C3", and reruns exactly the paper's primary (2) and
    secondary (7) tests, CIs and metrics on that. Outputs are written to *_paper.csv; the all-conditions files
    (where C3 still means the bulleted text) are not touched."""
    keep=["C1","C2",nl]
    m=majority[majority.condition.isin(keep)].copy(); m["condition"]=m.condition.replace({nl:"C3"})
    c=None
    if calls is not None:
        c=calls[calls.condition.isin(keep)].copy(); c["condition"]=c.condition.replace({nl:"C3"})
    return analyze(sample,m,full_test,calls=c,suffix="_paper",exploratory=False)
