# Prompts used in the experiment

Judge: `gpt-4o-mini-2024-07-18`, temperature 0, JSON output mode. Example case: `case_0000` (the same case is used for every condition).

## System prompt, direct answer (`adult-error-judge-v2`) - conditions C1-C8
```
You are evaluating whether a binary machine-learning classifier prediction matches the supplied individual record. Use only the provided information and prediction; the true label is not provided. Return exactly JSON: {"judgment":"correct"} or {"judgment":"incorrect"}. Do not add prose.
```

## System prompt, chain-of-thought ablation (`adult-error-judge-v3-cot`, `--cot`)
```
You are evaluating whether a binary machine-learning classifier prediction matches the supplied individual record. Use only the provided information and prediction; the true label is not provided. Think step by step in a short 'reasoning' field (at most 120 words), then give your final answer. Return exactly JSON with the keys in this order: {"reasoning":"...","judgment":"correct"} or {"reasoning":"...","judgment":"incorrect"}.
```

## User prompts (identical wording across conditions; only the explanation block differs; top-k conditions use k=3)

### C1: Prediction only
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K"
}
```

### C2: Numerical SHAP (all features)
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "numerical_shap_explanation": {
    "base_value_raw_log_odds": -2.44,
    "feature_attributions_raw_log_odds": {
      "education-num": -1.05,
      "occupation": 0.77,
      "age": 0.6000000000000001,
      "relationship": 0.53,
      "marital-status": 0.52,
      "hours-per-week": 0.5,
      "native-country": 0.48,
      "workclass": 0.25,
      "capital-gain": -0.24,
      "sex": 0.11,
      "capital-loss": -0.07,
      "race": 0.02
    },
    "direction": "Positive increases score for >50K; negative decreases it."
  }
}
```

### C3: Bulleted template text SHAP (all features)
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "template_generated_natural_language_explanation": "Base value (raw log-odds): -2.44.\nPositive contributions increase the model score for >50K; negative contributions decrease it.\n- education-num = 4: -1.05.\n- occupation = Exec-managerial: +0.77.\n- age = 60: +0.60.\n- relationship = Husband: +0.53.\n- marital-status = Married-civ-spouse: +0.52.\n- hours-per-week = 55: +0.50.\n- native-country = Ireland: +0.48.\n- workclass = Self-emp-inc: +0.25.\n- capital-gain = 0: -0.24.\n- sex = Male: +0.11.\n- capital-loss = 0: -0.07.\n- race = White: +0.02."
}
```

### C4: Natural-language sentences SHAP (all features)
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "template_generated_natural_language_explanation": "The model starts from a baseline raw log-odds score of -2.44 for the >50K class; positive contributions raise the score for >50K and negative contributions lower it. The strongest contribution comes from years of education (4), which lowers the score by 1.05. Occupation (Exec-managerial) raises the score by 0.77. Age (60) raises the score by 0.60. Relationship status (Husband) raises the score by 0.53. Marital status (Married-civ-spouse) raises the score by 0.52. Hours worked per week (55) raises the score by 0.50. Native country (Ireland) raises the score by 0.48. Work class (Self-emp-inc) raises the score by 0.25. Capital gain (0) lowers the score by 0.24. Sex (Male) raises the score by 0.11. Capital loss (0) lowers the score by 0.07. Race (White) raises the score by 0.02."
}
```

### C5: Prediction + classifier probability
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "classifier_predicted_class_probability": 0.5
}
```

### C6: Numerical SHAP + classifier probability
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "classifier_predicted_class_probability": 0.5,
  "numerical_shap_explanation": {
    "base_value_raw_log_odds": -2.44,
    "feature_attributions_raw_log_odds": {
      "education-num": -1.05,
      "occupation": 0.77,
      "age": 0.6000000000000001,
      "relationship": 0.53,
      "marital-status": 0.52,
      "hours-per-week": 0.5,
      "native-country": 0.48,
      "workclass": 0.25,
      "capital-gain": -0.24,
      "sex": 0.11,
      "capital-loss": -0.07,
      "race": 0.02
    },
    "direction": "Positive increases score for >50K; negative decreases it."
  }
}
```

### C7: Numerical SHAP, top-3 + remainder
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "numerical_shap_explanation": {
    "base_value_raw_log_odds": -2.44,
    "feature_attributions_raw_log_odds": {
      "education-num": -1.05,
      "occupation": 0.77,
      "age": 0.6
    },
    "all_other_features_combined_raw_log_odds": 2.11,
    "direction": "Positive increases score for >50K; negative decreases it.",
    "note": "Only the 3 features with the largest absolute attribution are listed individually; the remaining features are summed in all_other_features_combined_raw_log_odds."
  }
}
```

### C8: Natural-language SHAP, top-3 + remainder
```
Assess whether this classifier prediction is correct.
{
  "input_features": {
    "age": 60,
    "workclass": "Self-emp-inc",
    "marital-status": "Married-civ-spouse",
    "occupation": "Exec-managerial",
    "relationship": "Husband",
    "race": "White",
    "sex": "Male",
    "capital-gain": 0,
    "capital-loss": 0,
    "hours-per-week": 55,
    "native-country": "Ireland",
    "education-num": 4
  },
  "classifier_prediction": "<=50K",
  "template_generated_natural_language_explanation": "The model starts from a baseline raw log-odds score of -2.44 for the >50K class; positive contributions raise the score for >50K and negative contributions lower it. Only the 3 features with the largest absolute contributions are described individually. The strongest contribution comes from years of education (4), which lowers the score by 1.05. Occupation (Exec-managerial) raises the score by 0.77. Age (60) raises the score by 0.60. Together, the remaining 9 features raise the score by 2.11."
}
```
