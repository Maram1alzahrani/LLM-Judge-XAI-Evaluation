import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import balanced_accuracy_score,precision_score,recall_score,f1_score,confusion_matrix
from src.config import FEATURES,TARGET,SEED,RESULTS,MODEL
from src.model import build_pipeline

def confidence_baseline(train,sample):
    path=MODEL/"training_metadata.json"
    if not path.exists(): raise FileNotFoundError("Train the classifier first.")
    meta=json.loads(path.read_text()); params=meta.get("best_params")
    if not params: raise ValueError("Final confidence baseline requires tuned best_params; do not use --no-tune.")
    pipe=build_pipeline().set_params(**params)
    cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
    probs=cross_val_predict(pipe,train[FEATURES],train[TARGET],cv=cv,
                            method="predict_proba",n_jobs=1)[:,1]
    wrong=((probs>=0.5).astype(int)!=train[TARGET].to_numpy()).astype(int)
    conf=np.maximum(probs,1-probs); best_t=-1.; best=-1.
    for t in np.unique(np.quantile(conf,np.linspace(0,1,201))):
        score=balanced_accuracy_score(wrong,(conf<t).astype(int))
        if score>best: best_t,best=float(t),score
    out=sample[["case_id","predicted_class_confidence","is_correct"]].copy()
    out["flagged_incorrect"]=(out.predicted_class_confidence<best_t).astype(int)
    out["threshold"]=best_t; out.to_csv(RESULTS/"confidence_baseline.csv",index=False)
    y=(1-out.is_correct).astype(int); p=out.flagged_incorrect
    tn,fp,fn,tp=confusion_matrix(y,p,labels=[0,1]).ravel()
    metrics={"n":len(out),"threshold":best_t,"oof_balanced_accuracy":best,
             "precision":precision_score(y,p,zero_division=0),"recall":recall_score(y,p,zero_division=0),
             "f1":f1_score(y,p,zero_division=0),"balanced_accuracy":balanced_accuracy_score(y,p),
             "tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp)}
    (RESULTS/"confidence_baseline_metrics.json").write_text(json.dumps(metrics,indent=2))
    print(metrics); return out
