"""All prompt construction lives here (no API access needed), so prompts can be inspected,
exported for the paper appendix, and fingerprinted exactly as sent.

Conditions
  C1  prediction only                                   (original)
  C2  numerical SHAP, all 12 features                   (original)
  C3  bulleted template text of the same SHAP values    (original; this is what the first
      version of the paper called "natural-language SHAP")
  C4  natural-language sentences of the same SHAP values (all 12 features)       [review item 1]
  C5  prediction + classifier probability                                          [review item 3]
  C6  numerical SHAP + classifier probability                                      [review item 3]
  C7  numerical SHAP, top-k features + combined remainder                          [review item 4]
  C8  natural-language sentences, top-k features + combined remainder              [review item 4]
"""
import json
from src.config import FEATURES, TOPK

# Unchanged from the original experiment (C1-C3 results depend on this exact text).
SYSTEM=("You are evaluating whether a binary machine-learning classifier prediction "
"matches the supplied individual record. Use only the provided information and "
"prediction; the true label is not provided. Return exactly JSON: "
'{"judgment":"correct"} or {"judgment":"incorrect"}. Do not add prose.')

# Chain-of-thought ablation: identical task wording, but the model may reason first.
SYSTEM_COT=("You are evaluating whether a binary machine-learning classifier prediction "
"matches the supplied individual record. Use only the provided information and "
"prediction; the true label is not provided. Think step by step in a short 'reasoning' "
"field (at most 120 words), then give your final answer. Return exactly JSON with the "
'keys in this order: {"reasoning":"...","judgment":"correct"} or '
'{"reasoning":"...","judgment":"incorrect"}.')

CONDITIONS={
 "C1":{"label":"Prediction only","shap":None,"conf":False,"topk":False},
 "C2":{"label":"Numerical SHAP (all features)","shap":"numeric","conf":False,"topk":False},
 "C3":{"label":"Bulleted template text SHAP (all features)","shap":"bullets","conf":False,"topk":False},
 "C4":{"label":"Natural-language sentences SHAP (all features)","shap":"sentences","conf":False,"topk":False},
 "C5":{"label":"Prediction + classifier probability","shap":None,"conf":True,"topk":False},
 "C6":{"label":"Numerical SHAP + classifier probability","shap":"numeric","conf":True,"topk":False},
 "C7":{"label":f"Numerical SHAP, top-{TOPK} + remainder","shap":"numeric","conf":False,"topk":True},
 "C8":{"label":f"Natural-language SHAP, top-{TOPK} + remainder","shap":"sentences","conf":False,"topk":True},
}
PRIMARY_CONDITIONS=["C1","C2","C3"]
EXTRA_CONDITIONS=["C4","C5","C6","C7","C8"]

def _need(row,col):
    v=row.get(col) if hasattr(row,"get") else None
    if v is None or (isinstance(v,float) and v!=v):
        raise ValueError(f"Explanation column '{col}' is missing. Run: python run_pipeline.py --stage explain-variants")
    return v

def build_prompt(case,shap_row,condition):
    """User message for one case under one condition. C1-C3 are byte-identical to the original code."""
    spec=CONDITIONS[condition]
    payload={"input_features":{f:case[f] for f in FEATURES},
             "classifier_prediction":">50K" if int(case.prediction)==1 else "<=50K"}
    if spec["conf"]:
        # probability the classifier assigned to the class it predicted (same quantity the confidence baseline uses)
        payload["classifier_predicted_class_probability"]=round(float(case.predicted_class_confidence),3)
    kind=spec["shap"]
    if kind=="numeric":
        if spec["topk"]:
            payload["numerical_shap_explanation"]={
                "base_value_raw_log_odds":round(float(shap_row.base_value),2),
                "feature_attributions_raw_log_odds":_need(shap_row,"shap_values_topk"),
                "all_other_features_combined_raw_log_odds":float(_need(shap_row,"shap_remainder_topk")),
                "direction":"Positive increases score for >50K; negative decreases it.",
                "note":f"Only the {TOPK} features with the largest absolute attribution are listed individually; "
                       "the remaining features are summed in all_other_features_combined_raw_log_odds."}
        else:
            payload["numerical_shap_explanation"]={"base_value_raw_log_odds":round(float(shap_row.base_value),2),
                "feature_attributions_raw_log_odds":shap_row.shap_values,
                "direction":"Positive increases score for >50K; negative decreases it."}
    elif kind=="bullets":
        payload["template_generated_natural_language_explanation"]=shap_row.template_explanation
    elif kind=="sentences":
        col="natural_language_explanation_topk" if spec["topk"] else "natural_language_explanation"
        # same JSON key as C3 so the only difference between C3 and C4 is the text itself
        payload["template_generated_natural_language_explanation"]=_need(shap_row,col)
    return "Assess whether this classifier prediction is correct.\n"+json.dumps(payload,indent=2,default=str)
