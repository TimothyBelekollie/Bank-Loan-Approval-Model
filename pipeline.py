"""Loan approval pipeline: train, audit, detect drift, retrain, gate."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to files, do not open windows
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from evidently import Report
from evidently.presets import DataDriftPreset
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder
from xgboost import XGBClassifier

# ---------- Settings: every choice in one place ----------
SEED = 42
THRESHOLD = 0.5
PARITY_LIMIT = 0.05
F1_LIMIT = 0.85
DRIFT_LIMIT = 0.30
P_VALUE_LIMIT = 0.01
WINDOW = 500
MODEL_NAME = "loan-approval-pipeline"
MODEL_PARAMS = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.1, "random_state": SEED}
REPORTS = Path("reports/pipeline")
NUMERICAL = ["person_age", "person_income", "person_emp_exp", "loan_amnt", "loan_int_rate",
             "loan_percent_income", "cb_person_cred_hist_length", "credit_score"]
CATEGORICAL = ["person_education", "person_home_ownership", "loan_intent",
               "previous_loan_defaults_on_file"]
FEATURES = NUMERICAL + CATEGORICAL
FOLDS = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


# ---------- Data ----------
def load_data():
    df = pd.read_csv("data/loan_data.csv")
    return df[df["person_age"] <= 100].copy()


def age_groups(data):
    return pd.cut(data["person_age"], bins=[0, 25, 35, 100],
                  labels=["25 and under", "26-35", "36 and over"]).astype(str)


# ---------- Model ----------
def build_model():
    education_order = ["High School", "Associate", "Bachelor", "Master", "Doctorate"]
    prepare = ColumnTransformer(
        transformers=[
            ("education", OrdinalEncoder(categories=[education_order]), ["person_education"]),
            ("categories", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
             ["person_home_ownership", "loan_intent", "previous_loan_defaults_on_file"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    )
    prepare.set_output(transform="pandas")
    return Pipeline([("prepare", prepare), ("model", XGBClassifier(**MODEL_PARAMS))])


def decide(model, data):
    return (model.predict_proba(data[FEATURES])[:, 1] >= THRESHOLD).astype(int)


# ---------- Audit ----------
def score_model(data, pred):
    truth, gender, age = data["loan_status"], data["person_gender"], age_groups(data)
    return {
        "macro_f1": f1_score(truth, pred, average="macro"),
        "accuracy": accuracy_score(truth, pred),
        "precision": precision_score(truth, pred),
        "recall": recall_score(truth, pred),
        "parity_gap_gender": demographic_parity_difference(truth, pred, sensitive_features=gender),
        "parity_gap_age": demographic_parity_difference(truth, pred, sensitive_features=age),
        "equalized_odds_gender": equalized_odds_difference(truth, pred, sensitive_features=gender),
        "equalized_odds_age": equalized_odds_difference(truth, pred, sensitive_features=age),
    }


def save_shap_chart(model, data, name):
    sample = model.named_steps["prepare"].transform(data[FEATURES].sample(2000, random_state=SEED))
    values = shap.TreeExplainer(model.named_steps["model"])(sample)
    shap.plots.beeswarm(values, max_display=12, show=False)
    plt.title(f"{name}: what drives the predictions")
    path = REPORTS / f"{name}_shap_summary.png"
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path


def register(name, model, scores, files, tags):
    with mlflow.start_run(run_name=name):
        mlflow.log_params({**MODEL_PARAMS, "threshold": THRESHOLD})
        mlflow.log_metrics(scores)
        mlflow.set_tags(tags)
        for file in files:
            mlflow.log_artifact(str(file))
        saved = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                         serialization_format="cloudpickle")
    version = saved.registered_model_version
    mlflow.MlflowClient().set_model_version_tag(MODEL_NAME, version, "name", name)
    return version


# ---------- Step 1 and 2: baseline ----------
def run_baseline(train):
    print("\n[1] Training and auditing v1-baseline")
    model = build_model()
    proba = cross_val_predict(model, train[FEATURES], train["loan_status"], cv=5, method="predict_proba")[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    scores = score_model(train, pred)
    scores["roc_auc"] = roc_auc_score(train["loan_status"], proba)

    model.fit(train[FEATURES], train["loan_status"])
    reference = train.assign(prediction=pred)
    reference.to_csv(REPORTS / "reference.csv", index=False)

    chart = save_shap_chart(model, train, "v1-baseline")
    version = register("v1-baseline", model, scores, [chart], {"stage": "baseline"})
    print(f"    macro F1 {scores['macro_f1']:.3f} | age gap {scores['parity_gap_age']:.3f} | saved as version {version}")
    return model, reference, scores, version


# ---------- Step 3: drift ----------
def simulate_production(live, seed):
    """Covariate drift (people change) and concept drift (the rule changes)."""
    new = live.copy()
    new["person_income"] = (new["person_income"] * 0.75).round()
    new["loan_amnt"] = (new["loan_amnt"] * 1.25).round()
    new["loan_int_rate"] = (new["loan_int_rate"] + 2).round(2)
    new["credit_score"] = new["credit_score"] - 40
    new["loan_percent_income"] = (new["loan_amnt"] / new["person_income"]).round(2)
    stricter = (new["loan_percent_income"] > 0.30) & (new["loan_status"] == 1)
    changed = stricter & (np.random.default_rng(seed).random(len(new)) < 0.40)
    new.loc[changed, "loan_status"] = 0
    return new


def find_drift(reference, production):
    report = Report([DataDriftPreset(
        columns=FEATURES, drift_share=DRIFT_LIMIT, num_method="ks", cat_method="chisquare",
        num_threshold=P_VALUE_LIMIT, cat_threshold=P_VALUE_LIMIT,
    )])
    result = report.run(current_data=production[FEATURES], reference_data=reference[FEATURES])
    result.save_html(str(REPORTS / "drift_report.html"))
    result.save_json(str(REPORTS / "drift_report.json"))
    return [metric["config"]["column"] for metric in result.dict()["metrics"]
            if metric["metric_name"].startswith("ValueDrift") and float(metric["value"]) < P_VALUE_LIMIT]


def rolling_macro_f1(production):
    scores = []
    for start in range(0, len(production) - WINDOW + 1, WINDOW):
        part = production.iloc[start:start + WINDOW]
        scores.append(f1_score(part["loan_status"], part["prediction"], average="macro"))
    return scores


def check_alarms(drifted, rolling_f1):
    reasons = []
    share = len(drifted) / len(FEATURES)
    if share > DRIFT_LIMIT:
        reasons.append(f"{share:.1%} of features drifted (limit {DRIFT_LIMIT:.0%})")
    if min(rolling_f1) < F1_LIMIT:
        reasons.append(f"rolling macro F1 fell to {min(rolling_f1):.3f} (limit {F1_LIMIT})")
    return reasons


# ---------- Retraining and gate ----------
def train_v2(train, recent):
    everyone = pd.concat([train, recent])
    weights = np.r_[np.ones(len(train)), np.full(len(recent), len(train) / len(recent))]
    return build_model().fit(everyone[FEATURES], everyone["loan_status"], model__sample_weight=weights)


def promotion_gate(new, old):
    blocks, warnings_found = [], []
    for group in ["gender", "age"]:
        if new[f"parity_gap_{group}"] >= PARITY_LIMIT:
            blocks.append(f"approval gap for {group} is {new[f'parity_gap_{group}']:.3f} (limit {PARITY_LIMIT})")
        if new[f"equalized_odds_{group}"] >= PARITY_LIMIT:
            warnings_found.append(f"equalized odds gap for {group} is {new[f'equalized_odds_{group}']:.3f}")
    if new["macro_f1"] <= old["macro_f1"]:
        blocks.append(f"macro F1 {new['macro_f1']:.3f} does not beat {old['macro_f1']:.3f}")
    if new["macro_f1"] < F1_LIMIT:
        warnings_found.append(f"macro F1 {new['macro_f1']:.3f} is still under {F1_LIMIT}")
    return blocks, warnings_found


def run_retraining(train, production, alarms):
    print("\n[3] Retraining")
    pred = pd.Series(0, index=production.index)
    for learn, check in FOLDS.split(production, production["loan_status"]):
        candidate = train_v2(train, production.iloc[learn])
        pred.iloc[check] = decide(candidate, production.iloc[check])
    old_scores = score_model(production, production["prediction"])
    new_scores = score_model(production, pred)
    print(f"    macro F1: v1 {old_scores['macro_f1']:.3f}, v2 {new_scores['macro_f1']:.3f}")

    print("\n[4] Promotion gate")
    blocks, warnings_found = promotion_gate(new_scores, old_scores)
    for text in blocks:
        print("    BLOCKED:", text)
    for text in warnings_found:
        print("    warning:", text)

    model = train_v2(train, production)
    chart = save_shap_chart(model, production, "v2-retrained")
    version = register("v2-retrained", model, new_scores,
                       [chart, REPORTS / "drift_report.html", REPORTS / "drift_report.json"],
                       {"retrain_reason": "; ".join(alarms),
                        "gate_result": "blocked" if blocks else "promoted",
                        "gate_notes": "; ".join(blocks + warnings_found) or "none"})
    return version, len(blocks) == 0


# ---------- Run everything ----------
def main():
    REPORTS.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(MODEL_NAME)
    client = mlflow.MlflowClient()

    data = load_data()
    train, test = train_test_split(data, test_size=0.2, stratify=data["loan_status"], random_state=SEED)
    live, _final = train_test_split(test, test_size=0.5, stratify=test["loan_status"], random_state=SEED)

    v1_model, reference, v1_scores, v1_version = run_baseline(train)
    if max(v1_scores["parity_gap_gender"], v1_scores["parity_gap_age"]) >= PARITY_LIMIT:
        print("    BLOCKED: v1 is not fair enough for production")
        return
    client.set_registered_model_alias(MODEL_NAME, "production", v1_version)

    print("\n[2] Checking a production batch for drift")
    production = simulate_production(live, seed=SEED)
    production["prediction"] = decide(v1_model, production)
    drifted = find_drift(reference, production)
    alarms = check_alarms(drifted, rolling_macro_f1(production))
    print("    drifted features:", ", ".join(drifted) or "none")
    if not alarms:
        print("    no alarm, v1 stays in production")
        return
    for reason in alarms:
        print("    ALERT:", reason)

    v2_version, passed = run_retraining(train, production, alarms)
    if passed:
        client.set_registered_model_alias(MODEL_NAME, "production", v2_version)
    live_version = client.get_model_version_by_alias(MODEL_NAME, "production").version
    print(f"\nDone. Version in production: {live_version}")


if __name__ == "__main__":
    main()