import os,json,time,hashlib
import pandas as pd
from openai import OpenAI
from tqdm import tqdm
from src.config import FEATURES,RESULTS,LLM_MODEL,PROMPT_VERSION,SEED

SYSTEM=("You are evaluating whether a binary machine-learning classifier prediction "
"matches the supplied individual record. Use only the provided information and "
"prediction; the true label is not provided. Return exactly JSON: "
'{"judgment":"correct"} or {"judgment":"incorrect"}. Do not add prose.')

def _run_id(sample, explanations=None):
    cols=["case_id",*FEATURES,"prediction"]
    fingerprint=sample[cols].sort_values("case_id").to_json(orient="records",default_handler=str)
    if explanations is not None:
        exp_cols=["case_id","base_value","shap_values","template_explanation"]
        exp_fingerprint=explanations[exp_cols].sort_values("case_id").to_json(orient="records",default_handler=str)
    else:
        exp_fingerprint="no-explanations"
    raw=fingerprint+exp_fingerprint+f"|{LLM_MODEL}|{PROMPT_VERSION}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

def _prompt(case,shap_row,condition):
    payload={"input_features":{f:case[f] for f in FEATURES},
             "classifier_prediction":">50K" if int(case.prediction)==1 else "<=50K"}
    if condition=="C2":
        payload["numerical_shap_explanation"]={"base_value_raw_log_odds":round(float(shap_row.base_value),2),
            "feature_attributions_raw_log_odds":shap_row.shap_values,
            "direction":"Positive increases score for >50K; negative decreases it."}
    if condition=="C3": payload["template_generated_natural_language_explanation"]=shap_row.template_explanation
    return "Assess whether this classifier prediction is correct.\n"+json.dumps(payload,indent=2,default=str)

def _parse(s):
    try:
        v=str(json.loads(s).get("judgment","")).lower().strip()
        return v if v in ("correct","incorrect") else None
    except Exception: return None

def _load_existing(path,run_id):
    old=pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not old.empty and ("experiment_id" not in old or set(old.experiment_id.dropna())!={run_id}):
        raise RuntimeError(f"{path.name} belongs to another/older experiment. Archive or delete it before a new run.")
    return old

def run_judge(sample,explanations,repeats=3):
    if not os.getenv("OPENAI_API_KEY"): raise RuntimeError("Set OPENAI_API_KEY in .env.")
    client=OpenAI(); path=RESULTS/"judge_calls.csv"; run_id=_run_id(sample,explanations)
    old=_load_existing(path,run_id); rows=old.to_dict("records") if not old.empty else []
    done=set(zip(old.case_id,old.condition,old.repeat.astype(int))) if not old.empty else set()
    lookup=explanations.set_index("case_id")
    for ci,cond in enumerate(["C1","C2","C3"]):
        shuffled=sample.sample(frac=1,random_state=SEED+100+ci)
        for _,case in tqdm(shuffled.iterrows(),total=len(shuffled),desc=cond):
            sh=lookup.loc[case.case_id]; prompt=_prompt(case,sh,cond)
            for rep in range(1,repeats+1):
                if (case.case_id,cond,rep) in done: continue
                result=None; raw=""; usage={}
                for attempt in range(2):
                    try:
                        r=client.chat.completions.create(model=LLM_MODEL,temperature=0,
                            response_format={"type":"json_object"},
                            messages=[{"role":"system","content":SYSTEM},{"role":"user","content":prompt}])
                        raw=r.choices[0].message.content or ""; result=_parse(raw)
                        usage={"prompt_tokens":getattr(r.usage,"prompt_tokens",None),
                               "completion_tokens":getattr(r.usage,"completion_tokens",None),
                               "total_tokens":getattr(r.usage,"total_tokens",None)}
                        if result: break
                    except Exception as e:
                        raw=f"API_ERROR: {type(e).__name__}: {e}"
                        if attempt==0: time.sleep(2)
                rows.append({"case_id":case.case_id,"condition":cond,"repeat":rep,
                    "judgment":result or "invalid","valid":int(result is not None),"raw_response":raw,
                    "model":LLM_MODEL,"prompt_version":PROMPT_VERSION,"experiment_id":run_id,
                    **usage,"timestamp_utc":pd.Timestamp.utcnow().isoformat()})
                done.add((case.case_id,cond,rep)); pd.DataFrame(rows).to_csv(path,index=False)
    calls=pd.DataFrame(rows); majority=[]
    for (cid,cond),g in calls.groupby(["case_id","condition"]):
        votes=g[g.valid==1].judgment.tolist()
        if len(votes)<2: decision="invalid"
        elif votes.count("incorrect")>votes.count("correct"): decision="incorrect"
        elif votes.count("correct")>votes.count("incorrect"): decision="correct"
        else: decision="tie"
        majority.append({"case_id":cid,"condition":cond,"majority_judgment":decision,
                         "valid_repeats":len(votes),
                         "unanimous":int(len(votes)==repeats and len(set(votes))==1)})
    m=pd.DataFrame(majority); m.to_csv(RESULTS/"judge_majority.csv",index=False)
    return m

def run_llm_only(sample):
    # Supplementary independent income-classification task, separate from C1-C3.
    if not os.getenv("OPENAI_API_KEY"): raise RuntimeError("Set OPENAI_API_KEY in .env.")
    client=OpenAI(); path=RESULTS/"llm_only.csv"; run_id=_run_id(sample)
    old=_load_existing(path,run_id); rows=old.to_dict("records") if not old.empty else []
    done=set((r["case_id"],int(r["repeat"])) for r in rows)
    system='Predict income class. Return JSON only: {"prediction":"<=50K"} or {"prediction":">50K"}.'
    for _,case in tqdm(sample.sample(frac=1,random_state=SEED+900).iterrows(),total=len(sample),desc="LLM-only"):
        if (case.case_id,1) in done: continue
        prompt=json.dumps({f:case[f] for f in FEATURES},default=str); val="invalid"; raw=""; usage={}
        for attempt in range(2):
            try:
                r=client.chat.completions.create(model=LLM_MODEL,temperature=0,response_format={"type":"json_object"},
                    messages=[{"role":"system","content":system},{"role":"user","content":prompt}])
                raw=r.choices[0].message.content or ""; p=json.loads(raw).get("prediction")
                usage={"prompt_tokens":getattr(r.usage,"prompt_tokens",None),
                       "completion_tokens":getattr(r.usage,"completion_tokens",None),
                       "total_tokens":getattr(r.usage,"total_tokens",None)}
                if p in ("<=50K",">50K"): val=0 if p=="<=50K" else 1; break
            except Exception as e: raw=f"{type(e).__name__}: {e}"
        rows.append({"case_id":case.case_id,"repeat":1,"prediction":val,"raw_response":raw,
                     "model":LLM_MODEL,"experiment_id":run_id,**usage})
        pd.DataFrame(rows).to_csv(path,index=False)
    return pd.DataFrame(rows)
