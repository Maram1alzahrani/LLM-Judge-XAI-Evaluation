# Reproducibility Package

Code, data, saved model artifacts, experiment outputs, and supplementary results for the study **“Can Large Language Models Detect Incorrect Machine Learning Predictions? A Comparative Study of SHAP Explanation Formats.”** The study evaluates whether GPT-4o-mini can identify incorrect LightGBM predictions when given the prediction alone or with SHAP explanations in different formats.

## Condition names

The code contains eight conditions. The three conditions used in the paper are:

| Paper | Code | Description |
|---|---|---|
| C1 | C1 | Classifier prediction only |
| C2 | C2 | Numerical SHAP attributions for all features |
| C3 | C4 | Template-generated natural-language SHAP explanations written as sentences, using the same attribution information as C2 |

**Important:** the paper's sentence-style condition C3 is labelled **C4** in the code and raw result files. Code condition C3 is an earlier, bulleted text version and is not the sentence-style condition reported as C3 in the revised paper.

The additional code conditions are C3 (earlier bulleted SHAP text), C5 (prediction plus classifier confidence), C6 (numerical SHAP plus classifier confidence), C7 (top-three numerical SHAP features plus a combined remainder), and C8 (top-three sentence-style SHAP features plus a combined remainder).

## Package contents

```text
run_pipeline.py                     Command-line entry point for the experiment pipeline
dump_prompts.py                    Exports the prompts used by each condition
requirements.txt                    Python dependencies
.env.example                        Example environment-variable configuration
src/                                Data preparation, LightGBM model, sampling, SHAP,
                                    prompt construction, LLM calls, baselines, and analysis
data/raw/                           Adult Income training and test source files
artifacts/prepared/                 Cleaned train/test datasets
artifacts/model/                    Saved LightGBM pipeline, test predictions, and metadata
artifacts/evaluation/               Fixed 600-case evaluation sample
artifacts/explanations/             Saved SHAP explanations and additional explanation variants
results/                            GPT judge calls, majority decisions, baselines, metrics,
                                    validity/unanimity summaries, paired tests, and bootstrap CIs
qwen_additional_judge_results_revised/  Qwen2.5-7B-Instruct supplementary-judge notebook,
                                        selected cases, raw calls, majority decisions, and summaries
```

## Setup

Use Python 3.10 or later. From the package directory, install the dependencies:

```bash
python -m pip install -r requirements.txt
```

The saved data, model, SHAP explanations, judge calls, and results are included, so the paper-aligned analysis can be regenerated without retraining the classifier or making new API calls.

## Reproduce the saved analyses

Run these commands from the package directory:

```bash
# Rebuild sentence-style and top-three explanation variants from saved SHAP values
python run_pipeline.py --stage explain-variants

# Regenerate the direct-answer analysis and paper-aligned CSV tables
python run_pipeline.py --stage analyze --nl-condition C4

# Regenerate the chain-of-thought analysis from its saved calls
python run_pipeline.py --stage analyze --cot

# Export the prompts for inspection / the paper appendix
python dump_prompts.py
```