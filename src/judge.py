import os,json,time,hashlib
import pandas as pd
from openai import OpenAI
from tqdm import tqdm
from src.config import FEATURES,RESULTS,LLM_MODEL,PROMPT_VERSION,PROMPT_VERSION_COT,SEED
from src.prompts import SYSTEM,SYSTEM_COT,CONDITIONS,PRIMARY_CONDITIONS,build_prompt

# Conditions whose rows were produced by the ORIGINAL code and fingerprint (see _legacy_run_id).
LEGACY_CONDITIONS={"C1","C2","C3"}

def _legacy_run_id(sample, explanations=None):
    """Original single run fingerprint, kept verbatim so previously collected C1-C3 calls remain valid."""
    cols=["case_id",*FEATURES,"prediction"]
    fingerprint=sample[cols].sort_values("case_id").to_json(orient="records",default_handler=str)
    if explanations is not None:
        exp_cols=["case_id","base_value","shap_values","template_explanation"]
        exp_fingerprint=explanations[exp_cols].sort_values("case_id").to_json(orient="records",default_handler=str)
    else:
        exp_fingerprint="no-explanations"
    raw=fingerprint+exp_fingerprint+f"|{LLM_MODEL}|{PROMPT_VERSION}"
    return hashlib.sha256(raw.encode()).hexdigest()[:16]

_run_id=_legacy_run_id   # used by run_llm_only (unchanged)

def _condition_id(sample,lookup,cond,system,version):
    """Per-condition fingerprint = hash of the exact system prompt + every user prompt that is sent."""
    h=hashlib.sha256()
    h.update(f"{system}|{LLM_MODEL}|{version}|{cond}".encode())
    for _,case in sample.sort_values("case_id").iterrows():
        h.update(build_prompt(case,lookup.loc[case.case_id],cond).encode())
    return h.hexdigest()[:16]

def _parse(s):
    try:
        v=str(json.loads(s).get("judgment","")).lower().strip()
        return v if v in ("correct","incorrect") else None
    except Exception: return None

def _check_existing(old,fingerprint,legacy_id,version,path):
    """Refuse to mix calls from a different prompt/model/sample. Checked per condition, so new
    conditions can be added to the same file without invalidating earlier ones."""
    if old.empty: return
    if "experiment_id" not in old or old.experiment_id.isna().any():
        raise RuntimeError(f"{path.name} has rows without an experiment_id. Archive or delete it before a new run.")
    for cond,g in old.groupby("condition"):
        if cond not in CONDITIONS:
            raise RuntimeError(f"{path.name} contains unknown condition '{cond}'.")
        allowed={fingerprint(cond)}
        if cond in LEGACY_CONDITIONS and version==PROMPT_VERSION and legacy_id: allowed.add(legacy_id)
        if set(g.experiment_id)-allowed:
            raise RuntimeError(f"{path.name}: rows for {cond} belong to another/older experiment "
                               "(prompt, explanation text, sample or model changed). Archive or delete them first.")
        if set(g.model)!={LLM_MODEL}:
            raise RuntimeError(f"{path.name}: rows for {cond} were produced by a different model than {LLM_MODEL}.")

def _call(client,system,prompt,cot):
    result=None; raw=""; usage={}; attempts=0
    for attempt in range(2):
        attempts=attempt+1
        try:
            kw=dict(model=LLM_MODEL,temperature=0,response_format={"type":"json_object"},
                    messages=[{"role":"system","content":system},{"role":"user","content":prompt}])
            if cot: kw["max_tokens"]=400
            r=client.chat.completions.create(**kw)
            raw=r.choices[0].message.content or ""; result=_parse(raw)
            usage={"prompt_tokens":getattr(r.usage,"prompt_tokens",None),
                   "completion_tokens":getattr(r.usage,"completion_tokens",None),
                   "total_tokens":getattr(r.usage,"total_tokens",None)}
            if result: break
        except Exception as e:
            raw=f"API_ERROR: {type(e).__name__}: {e}"
            if attempt==0: time.sleep(2)
    return result,raw,usage,attempts

def run_judge(sample,explanations,repeats=3,conditions=None,cot=False):
    """conditions: list such as ["C1","C2","C3"] (default) or any of C1..C8.
    cot=True runs the chain-of-thought ablation and writes judge_calls_cot.csv / judge_majority_cot.csv."""
    conditions=list(conditions or PRIMARY_CONDITIONS)
    unknown=[c for c in conditions if c not in CONDITIONS]
    if unknown: raise ValueError(f"Unknown condition(s): {unknown}. Valid: {list(CONDITIONS)}")
    system,version,suffix=(SYSTEM_COT,PROMPT_VERSION_COT,"_cot") if cot else (SYSTEM,PROMPT_VERSION,"")
    client=None   # created lazily: an API key is only needed if calls are actually pending
    path=RESULTS/f"judge_calls{suffix}.csv"
    lookup=explanations.set_index("case_id")
    cache={}
    def fingerprint(c):
        if c not in cache: cache[c]=_condition_id(sample,lookup,c,system,version)
        return cache[c]
    legacy_id=None if cot else _legacy_run_id(sample,explanations)
    old=pd.read_csv(path) if path.exists() else pd.DataFrame()
    _check_existing(old,fingerprint,legacy_id,version,path)
    rows=old.to_dict("records") if not old.empty else []
    done=set(zip(old.case_id,old.condition,old.repeat.astype(int))) if not old.empty else set()
    order=list(CONDITIONS)
    for cond in conditions:
        ci=order.index(cond)                                  # C1,C2,C3 keep their original shuffle seeds
        shuffled=sample.sample(frac=1,random_state=SEED+100+ci)
        for _,case in tqdm(shuffled.iterrows(),total=len(shuffled),desc=cond+(" (CoT)" if cot else "")):
            prompt=build_prompt(case,lookup.loc[case.case_id],cond)
            for rep in range(1,repeats+1):
                if (case.case_id,cond,rep) in done: continue
                if client is None:
                    if not os.getenv("OPENAI_API_KEY"): raise RuntimeError("Set OPENAI_API_KEY in .env (new API calls are needed).")
                    client=OpenAI()
                result,raw,usage,attempts=_call(client,system,prompt,cot)
                rows.append({"case_id":case.case_id,"condition":cond,"repeat":rep,
                    "judgment":result or "invalid","valid":int(result is not None),"raw_response":raw,
                    "model":LLM_MODEL,"prompt_version":version,"experiment_id":fingerprint(cond),
                    **usage,"attempts":attempts,"timestamp_utc":pd.Timestamp.now(tz="UTC").isoformat()})
                done.add((case.case_id,cond,rep)); pd.DataFrame(rows).to_csv(path,index=False)
    calls=pd.DataFrame(rows)
    return _majority(calls,repeats,RESULTS/f"judge_majority{suffix}.csv")

def _majority(calls,repeats,out_path):
    # Majority of valid votes. Needs repeats//2+1 valid votes: 2 of 3 (identical to the original rule), 1 of 1 for --repeats 1.
    need=repeats//2+1
    majority=[]
    for (cid,cond),g in calls.groupby(["case_id","condition"]):
        votes=g[g.valid==1].judgment.tolist()
        if len(votes)<need: decision="invalid"
        elif votes.count("incorrect")>votes.count("correct"): decision="incorrect"
        elif votes.count("correct")>votes.count("incorrect"): decision="correct"
        else: decision="tie"
        majority.append({"case_id":cid,"condition":cond,"majority_judgment":decision,
                         "valid_repeats":len(votes),
                         "unanimous":int(len(votes)==repeats and len(set(votes))==1)})
    m=pd.DataFrame(majority); m.to_csv(out_path,index=False)
    return m

def run_llm_only(sample):
    # Supplementary independent income-classification task, separate from the error-detection conditions.
    client=None; path=RESULTS/"llm_only.csv"; run_id=_run_id(sample)
    old=pd.read_csv(path) if path.exists() else pd.DataFrame()
    if not old.empty and ("experiment_id" not in old or set(old.experiment_id.dropna())!={run_id}):
        raise RuntimeError(f"{path.name} belongs to another/older experiment. Archive or delete it before a new run.")
    rows=old.to_dict("records") if not old.empty else []
    done=set((r["case_id"],int(r["repeat"])) for r in rows)
    system='Predict income class. Return JSON only: {"prediction":"<=50K"} or {"prediction":">50K"}.'
    for _,case in tqdm(sample.sample(frac=1,random_state=SEED+900).iterrows(),total=len(sample),desc="LLM-only"):
        if (case.case_id,1) in done: continue
        if client is None:
            if not os.getenv("OPENAI_API_KEY"): raise RuntimeError("Set OPENAI_API_KEY in .env (new API calls are needed).")
            client=OpenAI()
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
