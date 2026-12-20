"""Write the exact prompts used in every condition to results/prompt_examples.md (for the paper appendix).
No API key, model or retraining needed:  python dump_prompts.py [--case case_0000]"""
import argparse, pandas as pd
from src.config import EVAL, RESULTS, TOPK, LLM_MODEL, PROMPT_VERSION, PROMPT_VERSION_COT
from src.explain import load_explanations
from src.prompts import SYSTEM, SYSTEM_COT, CONDITIONS, build_prompt

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--case",default=None); a=ap.parse_args()
    sample=pd.read_csv(EVAL/"evaluation_sample.csv"); expl=load_explanations().set_index("case_id")
    sel=sample[sample.case_id==a.case] if a.case else sample.iloc[[0]]
    case=next(sel.iterrows())[1]     # iterrows, exactly as the judge does, so numbers are rendered as numbers
    out=[f"# Prompts used in the experiment\n",
         f"Judge: `{LLM_MODEL}`, temperature 0, JSON output mode. Example case: `{case.case_id}` (the same case is used for every condition).\n",
         f"## System prompt, direct answer (`{PROMPT_VERSION}`) - conditions C1-C8\n```\n{SYSTEM}\n```\n",
         f"## System prompt, chain-of-thought ablation (`{PROMPT_VERSION_COT}`, `--cot`)\n```\n{SYSTEM_COT}\n```\n",
         f"## User prompts (identical wording across conditions; only the explanation block differs; top-k conditions use k={TOPK})\n"]
    for c,spec in CONDITIONS.items():
        try: prompt=build_prompt(case,expl.loc[case.case_id],c)
        except ValueError as e: prompt=f"(not available: {e})"
        out.append(f"### {c}: {spec['label']}\n```\n{prompt}\n```\n")
    (RESULTS/"prompt_examples.md").write_text("\n".join(out)); print("Wrote",RESULTS/"prompt_examples.md")

if __name__=="__main__": main()
