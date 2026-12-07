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

def _bootstrap(g,a,b,metric,n=10000,seed=42):
    wide=g.pivot(index="case_id",columns="condition",values="y_pred")
    truth=g.drop_duplicates("case_id").set_index("case_id").y_true
    ids=wide.dropna(subset=[a,b]).index; wide=wide.loc[ids]; truth=truth.loc[ids]
    strata=[np.flatnonzero(truth.to_numpy()==v) for v in (0,1)]
    rng=np.random.default_rng(seed); diffs=[]
    for _ in range(n):
        ix=np.concatenate([rng.choice(s,len(s),replace=True) for s in strata if len(s)])
        yt=truth.to_numpy()[ix].astype(int)
        ma=_metrics(yt,wide[a].to_numpy()[ix].astype(int))[metric]
        mb=_metrics(yt,wide[b].to_numpy()[ix].astype(int))[metric]
        diffs.append(ma-mb)
    return np.quantile(diffs,[.025,.975]).tolist()

def analyze(sample,majority,full_test):
    d=majority.merge(sample[["case_id","is_correct"]],on="case_id",validate="many_to_one")
    d["y_true"]=(1-d.is_correct).astype(int)
    d=d[d.majority_judgment.isin(["correct","incorrect"])].copy()
    d["y_pred"]=(d.majority_judgment=="incorrect").astype(int)
    d["accepted"]=(d.majority_judgment=="correct").astype(int)
    d["judgment_correct"]=(d.y_pred==d.y_true).astype(int)
    d["detects_error"]=d.y_pred
    d["accepts_correct"]=d.accepted
    prevalence=float(1-full_test.is_correct.mean()); rows=[]
    for cond,g in d.groupby("condition"):
        m=_metrics(g.y_true.to_numpy(),g.y_pred.to_numpy())
        den=m["recall"]*prevalence+(1-m["specificity"])*(1-prevalence)
        rows.append({"condition":cond,"n":len(g),"precision_balanced_sample":m["precision"],
                     "adjusted_precision_natural_prevalence":m["recall"]*prevalence/den if den else np.nan,**m})
    pd.DataFrame(rows).to_csv(RESULTS/"metrics.csv",index=False)
    d.groupby(["condition","y_true"]).accepted.mean().reset_index().to_csv(RESULTS/"acceptance_rates.csv",index=False)
    specs=[
      ("C2","C1","primary_H1_C2_vs_C1","judgment_correct","all","primary"),
      ("C3","C2","primary_H2_C3_vs_C2","judgment_correct","all","primary"),
      ("C3","C1","secondary_C3_vs_C1_all","judgment_correct","all","secondary"),
      ("C2","C1","secondary_C2_vs_C1_errors","detects_error","errors","secondary"),
      ("C3","C2","secondary_C3_vs_C2_errors","detects_error","errors","secondary"),
      ("C3","C1","secondary_C3_vs_C1_errors","detects_error","errors","secondary"),
      ("C2","C1","secondary_C2_vs_C1_correct","accepts_correct","correct","secondary"),
      ("C3","C2","secondary_C3_vs_C2_correct","accepts_correct","correct","secondary"),
      ("C3","C1","secondary_C3_vs_C1_correct","accepts_correct","correct","secondary")]
    tests=[]
    for a,b,label,outcome,subset,family in specs:
        g=d if subset=="all" else d[d.y_true==(1 if subset=="errors" else 0)]
        tests.append({"family":family,"comparison":label,"condition_a":a,"condition_b":b,
                      "subset":subset,**_mcnemar(g,a,b,outcome)})
    t=pd.DataFrame(tests); t["holm_adjusted_p"]=np.nan
    for fam,idx in t.groupby("family").groups.items():
        t.loc[idx,"holm_adjusted_p"]=_holm(t.loc[idx,"p_value"].to_numpy())
    t.to_csv(RESULTS/"paired_tests.csv",index=False)
    cis=[]
    for a,b,label in [("C2","C1","H1_C2_minus_C1"),("C3","C2","H2_C3_minus_C2"),("C3","C1","C3_minus_C1")]:
        for metric in ["balanced_accuracy","recall"]:
            lo,hi=_bootstrap(d,a,b,metric,10000,42)
            cis.append({"comparison":label,"metric":metric,"ci_95_lower":lo,"ci_95_upper":hi,"n_bootstrap":10000})
    pd.DataFrame(cis).to_csv(RESULTS/"paired_bootstrap_ci.csv",index=False)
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
        (RESULTS/"confidence_baseline_evaluation_metrics.json").write_text(json.dumps({"n":len(c),**_metrics(y,p)},indent=2))
    print(pd.read_csv(RESULTS/"metrics.csv"))
    return pd.read_csv(RESULTS/"metrics.csv"),t
