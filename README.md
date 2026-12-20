Code, data and results for the paper. A GPT-4o-mini judge decides whether a fixed LightGBM prediction is correct, under different explanation formats.

**Note on condition names:** the condition called **C4** in the code and result files is **C3** in the paper (natural-language SHAP written as sentences). C1 and C2 are the same in both.

## Contents
```
run_pipeline.py     entry point for all stages
dump_prompts.py     writes the exact prompts to results/prompt_examples.md
src/                data, model, sampling, SHAP/explanations, prompts, judge, baselines, analysis
data/raw/           Adult Income train/test files
artifacts/          trained LightGBM model, predictions, 600-case evaluation sample, SHAP values
results/            all judge calls, majority votes, metrics, tests, confidence intervals
Additional_LLM_Judge/   Qwen2.5-7B-Instruct notebook and calls
```
The files `results/*_paper.csv` are tables may be used in the paper (C4 reported as C3).

## Run (Python 3.13; no API key and no retraining needed)
```bash
pip install -r requirements.txt

python run_pipeline.py --stage explain-variants
python run_pipeline.py --stage judge --conditions all
python run_pipeline.py --stage judge --cot --conditions C1,C2,C4 --repeats 1
python run_pipeline.py --stage analyze --nl-condition C4
python run_pipeline.py --stage analyze --cot
```
These re-read the saved judge calls (no API calls) and regenerate every table in `results/`.

To collect new judge answers, copy `.env.example` to `.env`, add `OPENAI_API_KEY`, and run e.g. `python run_pipeline.py --stage judge --conditions C4`.

Do not run `--stage all`, `train`, `sample` or `explain` unless you want a from-scratch replication: they retrain the model and overwrite the saved sample and SHAP values.
