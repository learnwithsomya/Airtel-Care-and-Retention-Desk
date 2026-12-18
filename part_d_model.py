"""Churn model training, leakage audit, model comparison, threshold selection, and scoring."""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

RANDOM_STATE = 42
NUMERIC_CANDIDATES = [
    "tenure_months",
    "monthly_charges_inr",
    "support_calls_30d",
    "autopay",
    "tickets_90d",
    "avg_resolution_hours",
    "high_priority_tickets",
    "usage_change_pct",
    "usage_3m_avg_gb",
]
CATEGORICAL_CANDIDATES = ["line", "contract"]
CLEAN_CANDIDATES = NUMERIC_CANDIDATES + CATEGORICAL_CANDIDATES

COST_PER_CONTACT_INR = 500.0
RETENTION_RATE = 0.35
RETAINED_VALUE_INR = 4800.0


def _load_features() -> pd.DataFrame:
    df = pd.read_csv("outputs/subscriber_features.csv", keep_default_na=True)
    df["tickets_90d"] = pd.to_numeric(df["tickets_90d"], errors="coerce").fillna(0.0)
    df["high_priority_tickets"] = (
        pd.to_numeric(df["high_priority_tickets"], errors="coerce").fillna(0.0)
    )
    df["avg_resolution_hours"] = pd.to_numeric(df["avg_resolution_hours"], errors="coerce")
    df["usage_change_pct"] = pd.to_numeric(df["usage_change_pct"], errors="coerce")
    df["usage_3m_avg_gb"] = pd.to_numeric(df["usage_3m_avg_gb"], errors="coerce")
    df["tenure_months"] = pd.to_numeric(df["tenure_months"], errors="coerce")
    df["monthly_charges_inr"] = pd.to_numeric(df["monthly_charges_inr"], errors="coerce")
    df["support_calls_30d"] = pd.to_numeric(df["support_calls_30d"], errors="coerce")
    df["autopay"] = pd.to_numeric(df["autopay"], errors="coerce")
    df["retention_offer_declined"] = pd.to_numeric(
        df["retention_offer_declined"], errors="coerce"
    ).fillna(0.0)
    df["churned"] = pd.to_numeric(df["churned"], errors="coerce").astype(int)
    return df


def _encode_clean_features(df: pd.DataFrame) -> pd.DataFrame:
    encoded = pd.get_dummies(
        df[CLEAN_CANDIDATES], columns=CATEGORICAL_CANDIDATES, drop_first=True
    ).astype(float)
    return encoded


def _make_pipeline(estimator):
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        estimator,
    )


def _build_models() -> dict[str, object]:
    models: dict[str, object] = {
        "lr": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "knn_k3": KNeighborsClassifier(n_neighbors=3, p=2),
        "knn_k5": KNeighborsClassifier(n_neighbors=5, p=2),
        "knn_k7": KNeighborsClassifier(n_neighbors=7, p=2),
        "knn_k9": KNeighborsClassifier(n_neighbors=9, p=2),
        "knn_k11": KNeighborsClassifier(n_neighbors=11, p=2),
        "knn_k7_manhattan": KNeighborsClassifier(n_neighbors=7, p=1),
        "dt_entropy": DecisionTreeClassifier(criterion="entropy", random_state=RANDOM_STATE),
        "dt_gini": DecisionTreeClassifier(criterion="gini", random_state=RANDOM_STATE),
        "dt_entropy_d4": DecisionTreeClassifier(
            criterion="entropy", max_depth=4, random_state=RANDOM_STATE
        ),
        "rf_10": RandomForestClassifier(n_estimators=10, random_state=RANDOM_STATE),
        "rf_20": RandomForestClassifier(n_estimators=20, random_state=RANDOM_STATE),
        "rf_50": RandomForestClassifier(n_estimators=50, random_state=RANDOM_STATE),
        "rf_100": RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        "gb_lr0.1": GradientBoostingClassifier(
            learning_rate=0.1, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
        "gb_lr0.5": GradientBoostingClassifier(
            learning_rate=0.5, max_depth=3, n_estimators=100, random_state=RANDOM_STATE
        ),
    }
    return models


def run_leakage_scan(df: pd.DataFrame, y: pd.Series, train_idx, test_idx) -> None:
    scan_cols = NUMERIC_CANDIDATES + ["retention_offer_declined", "cancellation_reason"]
    scan_rows = []

    for col in scan_cols:
        if col == "cancellation_reason":
            vals = (
                df["cancellation_reason"]
                .fillna("")
                .astype(str)
                .str.strip()
                .ne("")
                .astype(float)
                .to_numpy()
            )
        else:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.isna().any():
                s = s.fillna(s.median())
            vals = s.to_numpy(dtype=float)

        auc = float(roc_auc_score(y.to_numpy(), vals))
        dir_free_auc = max(auc, 1.0 - auc)
        scan_rows.append(
            {
                "feature": col,
                "single_feature_auc": round(dir_free_auc, 4),
                "flagged": bool(dir_free_auc >= 0.90),
            }
        )

    with open("outputs/leakage_scan.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "single_feature_auc", "flagged"])
        writer.writeheader()
        writer.writerows(scan_rows)

    X_clean = _encode_clean_features(df)
    X_train_c, X_test_c = X_clean.loc[train_idx], X_clean.loc[test_idx]
    y_train, y_test = y.loc[train_idx], y.loc[test_idx]

    pipe_clean = _make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    pipe_clean.fit(X_train_c, y_train)
    probs_clean = pipe_clean.predict_proba(X_test_c)[:, 1]
    auc_clean = float(roc_auc_score(y_test, probs_clean))
    coefs_clean = np.abs(pipe_clean.named_steps["logisticregression"].coef_[0])

    df_leaks = df.copy()
    df_leaks["leak_cancellation_reason"] = (
        df_leaks["cancellation_reason"].fillna("").astype(str).str.strip().ne("").astype(float)
    )
    X_leaks = pd.concat(
        [
            X_clean,
            df_leaks[["retention_offer_declined", "leak_cancellation_reason"]].astype(float),
        ],
        axis=1,
    )
    X_train_l, X_test_l = X_leaks.loc[train_idx], X_leaks.loc[test_idx]

    pipe_leaks = _make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    pipe_leaks.fit(X_train_l, y_train)
    probs_leaks = pipe_leaks.predict_proba(X_test_l)[:, 1]
    auc_leaks = float(roc_auc_score(y_test, probs_leaks))
    coefs_leaks = np.abs(pipe_leaks.named_steps["logisticregression"].coef_[0])

    def _coef_stats(arr: np.ndarray) -> tuple[float, float]:
        sorted_desc = np.sort(arr)[::-1]
        largest = float(sorted_desc[0])
        others = sorted_desc[1:] if len(sorted_desc) > 1 else sorted_desc
        return largest, float(np.median(others))

    max_c, med_c = _coef_stats(coefs_clean)
    max_l, med_l = _coef_stats(coefs_leaks)

    comp_rows = [
        {
            "variant": "clean",
            "test_auc": round(auc_clean, 4),
            "largest_abs_coefficient": round(max_c, 4),
            "median_abs_other_coefficients": round(med_c, 4),
        },
        {
            "variant": "with_leaks",
            "test_auc": round(auc_leaks, 4),
            "largest_abs_coefficient": round(max_l, 4),
            "median_abs_other_coefficients": round(med_l, 4),
        },
    ]
    with open("outputs/leakage_model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "variant",
                "test_auc",
                "largest_abs_coefficient",
                "median_abs_other_coefficients",
            ],
        )
        writer.writeheader()
        writer.writerows(comp_rows)


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    df = _load_features()
    X = _encode_clean_features(df)
    y = df["churned"]

    indices = np.arange(len(df))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    # Task 1: Baseline & split summary
    lazy_preds = np.zeros(len(y_test), dtype=int)
    split_summary = {
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "train_churners": int(y_train.sum()),
        "test_churners": int(y_test.sum()),
        "lazy_accuracy": round(float(accuracy_score(y_test, lazy_preds)), 4),
        "lazy_recall": 0,
    }

    # Task 2: Leakage scan & comparison
    run_leakage_scan(df, y, train_idx, test_idx)

    # Task 3: Compare 16 models with 5-fold StratifiedKFold
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model_rows = []
    for name, est in _build_models().items():
        pipe = _make_pipeline(est)
        t0 = time.perf_counter()
        res = cross_validate(
            pipe,
            X_train,
            y_train,
            cv=cv,
            scoring=["f1", "roc_auc", "accuracy"],
            return_train_score=True,
        )
        elapsed = (time.perf_counter() - t0) / 5.0
        auc_mean = float(np.mean(res["test_roc_auc"]))
        auc_std = float(np.std(res["test_roc_auc"], ddof=1))
        model_rows.append(
            {
                "model": name,
                "cv_f1_mean": round(float(np.mean(res["test_f1"])), 4),
                "cv_f1_std": round(float(np.std(res["test_f1"], ddof=1)), 4),
                "cv_auc_mean": round(auc_mean, 4),
                "cv_auc_std": round(auc_std, 4),
                "cv_auc_low": round(auc_mean - 2.0 * auc_std, 4),
                "cv_auc_high": round(auc_mean + 2.0 * auc_std, 4),
                "cv_accuracy_mean": round(float(np.mean(res["test_accuracy"])), 4),
                "train_accuracy_mean": round(float(np.mean(res["train_accuracy"])), 4),
                "fit_seconds_mean": round(float(elapsed), 6),
            }
        )

    with open("outputs/model_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "model",
                "cv_f1_mean",
                "cv_f1_std",
                "cv_auc_mean",
                "cv_auc_std",
                "cv_auc_low",
                "cv_auc_high",
                "cv_accuracy_mean",
                "train_accuracy_mean",
                "fit_seconds_mean",
            ],
        )
        writer.writeheader()
        writer.writerows(model_rows)

    # Task 4: Imbalance strategies (none, class_weight_balanced, smote)
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()
    X_train_imp = imputer.fit_transform(X_train)
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_test_scaled = scaler.transform(imputer.transform(X_test))

    smote = SMOTE(random_state=RANDOM_STATE)
    X_smote, y_smote = smote.fit_resample(X_train_scaled, y_train.to_numpy())
    split_summary["smote_train_rows"] = int(len(y_smote))
    split_summary["smote_train_churners"] = int(np.sum(y_smote == 1))
    Path("outputs/split_and_baseline.json").write_text(
        json.dumps(split_summary, indent=2), encoding="utf-8"
    )

    lr_none = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(
        X_train_scaled, y_train
    )
    lr_bal = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
    ).fit(X_train_scaled, y_train)
    lr_smote = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE).fit(
        X_smote, y_smote
    )

    imb_rows = []
    for strategy, clf in [
        ("none", lr_none),
        ("class_weight_balanced", lr_bal),
        ("smote", lr_smote),
    ]:
        probs = clf.predict_proba(X_test_scaled)[:, 1]
        preds = (probs >= 0.5).astype(int)
        imb_rows.append(
            {
                "strategy": strategy,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, preds, zero_division=0)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            }
        )

    with open("outputs/imbalance_comparison.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["strategy", "accuracy", "precision", "recall", "f1", "roc_auc"]
        )
        writer.writeheader()
        writer.writerows(imb_rows)

    # Task 5: Threshold sweep by INR net value
    test_probs = lr_none.predict_proba(X_test_scaled)[:, 1]
    y_test_arr = y_test.to_numpy()
    thresholds = [round(0.10 + 0.05 * i, 2) for i in range(13)]
    thresh_rows = []

    best_net_val = -float("inf")
    chosen_t = 0.30
    best_f1 = -1.0
    f1_opt_t = 0.30
    net_at_f1_opt = 0.0

    for t in thresholds:
        preds = (test_probs >= t).astype(int)
        tp = int(np.sum((preds == 1) & (y_test_arr == 1)))
        fp = int(np.sum((preds == 1) & (y_test_arr == 0)))
        fn = int(np.sum((preds == 0) & (y_test_arr == 1)))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        net_val = tp * RETENTION_RATE * RETAINED_VALUE_INR - (tp + fp) * COST_PER_CONTACT_INR

        thresh_rows.append(
            {
                "threshold": f"{t:.2f}",
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "net_value_inr": round(net_val, 2),
            }
        )

        if net_val > best_net_val:
            best_net_val = net_val
            chosen_t = t
        if f1 > best_f1:
            best_f1 = f1
            f1_opt_t = t
            net_at_f1_opt = net_val

    with open("outputs/threshold_table.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "threshold",
                "tp",
                "fp",
                "fn",
                "precision",
                "recall",
                "f1",
                "net_value_inr",
            ],
        )
        writer.writeheader()
        writer.writerows(thresh_rows)

    chosen_payload = {
        "threshold": chosen_t,
        "net_value_inr": round(best_net_val, 2),
        "f1_optimal_threshold": f1_opt_t,
        "net_value_at_f1_optimal_inr": round(net_at_f1_opt, 2),
    }
    Path("outputs/chosen_threshold.json").write_text(
        json.dumps(chosen_payload, indent=2), encoding="utf-8"
    )

    # Task 6: Coefficients & out-of-fold churn scores
    coefs = lr_none.coef_[0]
    coef_rows = [
        {"feature": feat, "coefficient": round(float(val), 4)}
        for feat, val in zip(X.columns, coefs)
    ]
    with open("outputs/lr_coefficients.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["feature", "coefficient"])
        writer.writeheader()
        writer.writerows(coef_rows)

    oof_pipe = _make_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
    oof_probs = cross_val_predict(
        oof_pipe, X, y, cv=cv, method="predict_proba"
    )[:, 1]
    oof_auc = float(roc_auc_score(y, oof_probs))

    def _risk_band(p: float, t: float) -> str:
        if p >= t:
            return "High"
        if p >= t / 2.0:
            return "Medium"
        return "Low"

    bands = [_risk_band(float(p), chosen_t) for p in oof_probs]
    scores_df = pd.DataFrame(
        {
            "subscriber_id": df["subscriber_id"].astype(str),
            "churn_probability": np.round(oof_probs, 4),
            "risk_band": bands,
        }
    )
    scores_df.to_csv("outputs/churn_scores.csv", index=False)

    rows_per_band = {
        b: int(sum(1 for x in bands if x == b)) for b in ("High", "Medium", "Low")
    }
    churn_rate_per_band = {}
    for b in ("High", "Medium", "Low"):
        mask = [x == b for x in bands]
        cnt = sum(mask)
        churn_rate_per_band[b] = round(
            float(y.to_numpy()[mask].mean()) if cnt > 0 else 0.0, 4
        )

    summary_payload = {
        "oof_roc_auc": round(oof_auc, 4),
        "threshold": chosen_t,
        "rows_per_band": rows_per_band,
        "churn_rate_per_band": churn_rate_per_band,
    }
    Path("outputs/churn_scores_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )

    print("Part D complete. Chosen threshold:", chosen_t, "OOF AUC:", round(oof_auc, 4))


if __name__ == "__main__":
    main()
