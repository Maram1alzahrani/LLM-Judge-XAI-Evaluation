from pathlib import Path
import os
from dotenv import load_dotenv
load_dotenv()
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/"data"/"raw"; PREP=ROOT/"artifacts"/"prepared"; MODEL=ROOT/"artifacts"/"model"
EVAL=ROOT/"artifacts"/"evaluation"; EXPL=ROOT/"artifacts"/"explanations"; RESULTS=ROOT/"results"
for p in [DATA,PREP,MODEL,EVAL,EXPL,RESULTS]: p.mkdir(parents=True,exist_ok=True)
SEED=int(os.getenv("RANDOM_STATE","42"))
LLM_MODEL=os.getenv("OPENAI_MODEL","gpt-4o-mini-2024-07-18")
PROMPT_VERSION="adult-error-judge-v2"
COLS=["age","workclass","fnlwgt","education","education-num","marital-status","occupation","relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
FEATURES=["age","workclass","marital-status","occupation","relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","education-num"]
TARGET="income"
CAT=["workclass","marital-status","occupation","relationship","race","sex","native-country"]
NUM=["age","capital-gain","capital-loss","hours-per-week","education-num"]

# --- additions for the revision (review responses) ---
PROMPT_VERSION_COT="adult-error-judge-v3-cot"   # chain-of-thought ablation (separate result files)
TOPK=int(os.getenv("TOPK","3"))                  # number of features shown in the top-k conditions (C7, C8)
VARIANTS=EXPL/"shap_explanation_variants.jsonl"  # extra explanation formats; the original SHAP file is never modified
