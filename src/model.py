# CORRECTION: The paper specifies LightGBM native categorical handling. This
# replaces one-hot encoding with a DataFrame-preserving categorical preprocessor.
# RETRAIN REQUIRED: changing the feature representation changes the trained model.
import json, joblib, platform
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score
from lightgbm import LGBMClassifier, __version__ as lightgbm_version
from src.config import FEATURES, CAT, NUM, TARGET, MODEL, SEED
import sklearn, pandas, shap

class AdultNativePreprocessor(BaseEstimator, TransformerMixin):
    def __init__(self, categorical_features=None, numeric_features=None):
        self.categorical_features=categorical_features
        self.numeric_features=numeric_features
    def fit(self, X, y=None):
        self.cat_=list(self.categorical_features or CAT)
        self.num_=list(self.numeric_features or NUM)
        self.levels_={}
        self.medians_={}
        for c in self.cat_:
            levels=list(pd.unique(X[c].astype("string").fillna("Unknown")))
            if "Unknown" not in levels: levels.append("Unknown")
            self.levels_[c]=levels
        for c in self.num_:
            m=pd.to_numeric(X[c],errors="coerce").median()
            self.medians_[c]=float(m) if pd.notna(m) else 0.0
        return self
    def transform(self, X):
        out=X[self.cat_+self.num_].copy()
        for c in self.cat_:
            s=out[c].astype("string").fillna("Unknown")
            s=s.where(s.isin(self.levels_[c]),"Unknown")
            out[c]=pd.Categorical(s,categories=self.levels_[c])
        for c in self.num_:
            out[c]=pd.to_numeric(out[c],errors="coerce").fillna(self.medians_[c]).astype(float)
        return out[FEATURES]

def build_pipeline():
    return Pipeline([
        ("preprocess",AdultNativePreprocessor(CAT,NUM)),
        ("model",LGBMClassifier(objective="binary",random_state=SEED,n_jobs=-1,
                                verbosity=-1,subsample_freq=1))
    ])

def train(train_df,tune=True):
    X,y=train_df[FEATURES],train_df[TARGET]
    pipe=build_pipeline()
    if tune:
        # CORRECTION: subsample_freq=1 activates the searched subsample parameter.
        params={"model__n_estimators":[150,250,400],"model__learning_rate":[0.03,0.05,0.08],
                "model__num_leaves":[15,31,50],"model__max_depth":[-1,8,12],
                "model__min_child_samples":[15,25,40],"model__subsample":[0.8,0.9,1.0],
                "model__colsample_bytree":[0.8,0.9,1.0]}
        cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=SEED)
        search=RandomizedSearchCV(pipe,params,n_iter=20,scoring="f1",cv=cv,
                                  random_state=SEED,n_jobs=-1,verbose=1,refit=True)
        search.fit(X,y); fitted=search.best_estimator_
        meta={"best_params":search.best_params_,"best_cv_f1":float(search.best_score_),
              "cv_splits":5,"cv_random_state":SEED,
              "preprocessing":"native LightGBM categorical features; Unknown category; numeric median imputation"}
    else:
        fitted=pipe.set_params(model__n_estimators=250,model__learning_rate=0.05,
                               model__num_leaves=31)
        fitted.fit(X,y); meta={"pilot_configuration":"fixed"}
    # CORRECTION: Save software versions alongside model configuration for reproducibility.
    meta["software_versions"]={"python":platform.python_version(),"pandas":pandas.__version__,
        "scikit_learn":sklearn.__version__,"lightgbm":lightgbm_version,"shap":shap.__version__}
    joblib.dump(fitted,MODEL/"lightgbm_pipeline.joblib")
    (MODEL/"training_metadata.json").write_text(json.dumps(meta,indent=2))
    print(meta); return fitted

def predict_test(model,test):
    d=test.copy()
    d["prediction"]=model.predict(test[FEATURES]).astype(int)
    p=model.predict_proba(test[FEATURES])[:,1]
    d["probability_positive"]=p
    d["predicted_class_confidence"]=np.maximum(p,1-p)
    d["is_correct"]=(d.prediction==d[TARGET]).astype(int)
    d.to_csv(MODEL/"full_test_predictions.csv",index=False)
    print("Test accuracy:",accuracy_score(d[TARGET],d.prediction))
    print("Test F1:",f1_score(d[TARGET],d.prediction))
    print("Natural test error prevalence:",1-d.is_correct.mean())
    return d
