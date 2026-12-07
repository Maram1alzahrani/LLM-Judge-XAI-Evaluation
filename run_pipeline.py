import argparse, joblib, pandas as pd
from src.config import PREP, MODEL, EVAL, EXPL, RESULTS
from src.data import prepare
from src.model import train, predict_test
from src.sample import sample_cases
from src.explain import explain
from src.judge import run_judge, run_llm_only
from src.baselines import confidence_baseline
from src.analyze import analyze

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=["all","prepare","train","sample","explain","judge","baselines","analyze"],default="all")
    ap.add_argument("--n-correct",type=int,default=300)
    ap.add_argument("--n-incorrect",type=int,default=300)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--no-tune",action="store_true")
    ap.add_argument("--skip-llm-only",action="store_true")
    a=ap.parse_args()
    if a.stage in ("all","prepare"):
        prepare()
        if a.stage=="prepare": return
    if a.stage in ("all","train"):
        tr=pd.read_csv(PREP/"train.csv"); te=pd.read_csv(PREP/"test.csv")
        model=train(tr,tune=not a.no_tune); pred=predict_test(model,te)
        if a.stage=="train": return
    if a.stage in ("all","sample"):
        pred=pd.read_csv(MODEL/"full_test_predictions.csv")
        sample=sample_cases(pred,a.n_correct,a.n_incorrect)
        if a.stage=="sample": return
    if a.stage in ("all","explain"):
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        model=joblib.load(MODEL/"lightgbm_pipeline.joblib")
        explanations=explain(model,sample)
        if a.stage=="explain": return
    if a.stage in ("all","judge"):
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        explanations=pd.read_json(EXPL/"shap_explanations.jsonl",lines=True)
        majority=run_judge(sample,explanations,a.repeats)
        if a.stage=="judge": return
    if a.stage in ("all","baselines"):
        tr=pd.read_csv(PREP/"train.csv"); sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        confidence_baseline(tr,sample)
        if not a.skip_llm_only: run_llm_only(sample)
        if a.stage=="baselines": return
    if a.stage in ("all","analyze"):
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        majority=pd.read_csv(RESULTS/"judge_majority.csv")
        full=pd.read_csv(MODEL/"full_test_predictions.csv")
        analyze(sample,majority,full)

if __name__=="__main__": main()
