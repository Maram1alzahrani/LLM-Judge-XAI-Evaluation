import argparse, joblib, pandas as pd
from src.config import PREP, MODEL, EVAL, EXPL, RESULTS
from src.prompts import CONDITIONS, PRIMARY_CONDITIONS, EXTRA_CONDITIONS

def _conditions(arg):
    if arg=="primary": return list(PRIMARY_CONDITIONS)          # C1, C2, C3 (original paper conditions)
    if arg=="extra": return list(EXTRA_CONDITIONS)              # C4-C8 (review-response conditions)
    if arg=="all": return list(CONDITIONS)
    out=[c.strip().upper() for c in arg.split(",") if c.strip()]
    bad=[c for c in out if c not in CONDITIONS]
    if bad: raise SystemExit(f"Unknown condition(s) {bad}. Valid: {list(CONDITIONS)} or primary/extra/all")
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--stage",choices=["all","prepare","train","sample","explain","explain-variants",
                                       "judge","baselines","analyze"],default="all")
    ap.add_argument("--n-correct",type=int,default=300)
    ap.add_argument("--n-incorrect",type=int,default=300)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--no-tune",action="store_true")
    ap.add_argument("--skip-llm-only",action="store_true")
    ap.add_argument("--conditions",default="primary",
                    help="judge stage: primary (C1,C2,C3) | extra (C4..C8) | all | comma list such as C4,C5")
    ap.add_argument("--cot",action="store_true",
                    help="judge/analyze stages: chain-of-thought ablation (separate *_cot result files)")
    ap.add_argument("--nl-condition",default=None,metavar="C4",
                    help="analyze stage: ALSO write *_paper.csv where this condition (e.g. C4, sentence-style text) "
                         "replaces C3 as the paper's natural-language condition (relabelled C3)")
    a=ap.parse_args()
    if a.stage in ("all","prepare"):
        from src.data import prepare
        prepare()
        if a.stage=="prepare": return
    if a.stage in ("all","train"):
        from src.model import train, predict_test
        tr=pd.read_csv(PREP/"train.csv"); te=pd.read_csv(PREP/"test.csv")
        model=train(tr,tune=not a.no_tune); pred=predict_test(model,te)
        if a.stage=="train": return
    if a.stage in ("all","sample"):
        from src.sample import sample_cases
        pred=pd.read_csv(MODEL/"full_test_predictions.csv")
        sample=sample_cases(pred,a.n_correct,a.n_incorrect)
        if a.stage=="sample": return
    if a.stage in ("all","explain"):
        from src.explain import explain
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        model=joblib.load(MODEL/"lightgbm_pipeline.joblib")
        explanations=explain(model,sample)      # also writes the extra explanation formats
        if a.stage=="explain": return
    if a.stage=="explain-variants":
        # NO model, NO retraining, NO SHAP recomputation: builds sentence-style and top-k text
        # from the SHAP values already saved in shap_explanations.jsonl.
        from src.explain import explain_variants
        explain_variants(pd.read_csv(EVAL/"evaluation_sample.csv")); return
    if a.stage in ("all","judge"):
        from src.explain import load_explanations
        from src.judge import run_judge
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        explanations=load_explanations()
        majority=run_judge(sample,explanations,a.repeats,_conditions(a.conditions),cot=a.cot)
        if a.stage=="judge": return
    if a.stage in ("all","baselines"):
        from src.baselines import confidence_baseline
        from src.judge import run_llm_only
        tr=pd.read_csv(PREP/"train.csv"); sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        confidence_baseline(tr,sample)
        if not a.skip_llm_only: run_llm_only(sample)
        if a.stage=="baselines": return
    if a.stage in ("all","analyze"):
        from src.analyze import analyze
        sample=pd.read_csv(EVAL/"evaluation_sample.csv")
        sfx="_cot" if a.cot else ""
        majority=pd.read_csv(RESULTS/f"judge_majority{sfx}.csv")
        calls=pd.read_csv(RESULTS/f"judge_calls{sfx}.csv")
        full=pd.read_csv(MODEL/"full_test_predictions.csv")
        analyze(sample,majority,full,calls=calls,suffix=sfx)
        if a.nl_condition:
            if a.cot: raise SystemExit("--nl-condition is for the direct-answer analysis (run without --cot).")
            from src.analyze import analyze_paper
            analyze_paper(sample,majority,full,calls=calls,nl=a.nl_condition.upper())

if __name__=="__main__": main()
