"""Statistical tests, sampling, CLT, confidence intervals, and error-rate simulations."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def _load_closed_tickets() -> pd.DataFrame:
    df = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    df["resolution_hours_num"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    closed = df[df["resolution_hours_num"].notna()].copy()
    closed["resolution_hours"] = closed["resolution_hours_num"].astype(float)
    closed["created_dt"] = pd.to_datetime(closed["created_at"], errors="coerce")
    return closed.reset_index(drop=True)


def write_descriptives_and_outliers(closed: pd.DataFrame) -> None:
    vals = closed["resolution_hours"]
    n = int(len(vals))
    mean = float(vals.mean())
    median = float(vals.median())
    std_sample = float(vals.std(ddof=1))
    std_pop = float(vals.std(ddof=0))
    skew = float(vals.skew())
    q1 = float(vals.quantile(0.25))
    q3 = float(vals.quantile(0.75))
    iqr = q3 - q1

    desc_rows = [
        {"metric": "n", "value": n},
        {"metric": "mean", "value": round(mean, 2)},
        {"metric": "median", "value": round(median, 2)},
        {"metric": "std_sample", "value": round(std_sample, 2)},
        {"metric": "std_population", "value": round(std_pop, 2)},
        {"metric": "skew", "value": round(skew, 2)},
        {"metric": "q1", "value": round(q1, 2)},
        {"metric": "q3", "value": round(q3, 2)},
    ]
    with open("outputs/descriptives.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["metric", "value"])
        writer.writeheader()
        writer.writerows(desc_rows)

    arr = vals.to_numpy(dtype=float)
    z_abs = np.abs((arr - mean) / std_pop) if std_pop > 0 else np.zeros_like(arr)

    outlier_rows = [
        {"method": "iqr", "parameter": 1.0, "count": int(np.sum(arr > q3 + 1.0 * iqr))},
        {"method": "iqr", "parameter": 1.5, "count": int(np.sum(arr > q3 + 1.5 * iqr))},
        {"method": "iqr", "parameter": 3.0, "count": int(np.sum(arr > q3 + 3.0 * iqr))},
        {"method": "z_score", "parameter": 3.0, "count": int(np.sum(z_abs > 3.0))},
    ]
    with open("outputs/outliers.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "parameter", "count"])
        writer.writeheader()
        writer.writerows(outlier_rows)


def _city_tvd(sample_cities: pd.Series, pop_cities: pd.Series) -> float:
    s_share = sample_cities.value_counts(normalize=True)
    p_share = pop_cities.value_counts(normalize=True)
    all_cities = sorted(set(s_share.index) | set(p_share.index))
    return float(0.5 * sum(abs(float(s_share.get(c, 0.0)) - float(p_share.get(c, 0.0))) for c in all_cities))


def write_sampling_and_clt(closed: pd.DataFrame) -> None:
    pop_mean = float(closed["resolution_hours"].mean())
    pop_cities = closed["city"]

    srs = closed.sample(400, random_state=7)
    stratified = closed.groupby("city", group_keys=False).sample(frac=400 / len(closed), random_state=7)
    convenience = closed.sort_values(["city", "ticket_id"]).iloc[:400]

    sampling_rows = [
        {
            "method": "srs",
            "n": int(len(srs)),
            "mean_error": round(abs(float(srs["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(_city_tvd(srs["city"], pop_cities), 4),
        },
        {
            "method": "stratified",
            "n": int(len(stratified)),
            "mean_error": round(abs(float(stratified["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(_city_tvd(stratified["city"], pop_cities), 4),
        },
        {
            "method": "convenience",
            "n": int(len(convenience)),
            "mean_error": round(abs(float(convenience["resolution_hours"].mean()) - pop_mean), 4),
            "city_tvd": round(_city_tvd(convenience["city"], pop_cities), 4),
        },
    ]
    with open("outputs/sampling.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "n", "mean_error", "city_tvd"])
        writer.writeheader()
        writer.writerows(sampling_rows)

    values = closed["resolution_hours"].to_numpy(dtype=float)
    rng = np.random.default_rng(42)
    sample_means = np.array(
        [float(rng.choice(values, size=50, replace=True).mean()) for _ in range(500)],
        dtype=float,
    )
    pop_sd = float(np.std(values, ddof=0))
    theoretical_se = float(pop_sd / np.sqrt(50.0))
    empirical_sd = float(np.std(sample_means, ddof=1))
    clt_payload = {
        "empirical_sd_of_means": round(empirical_sd, 4),
        "theoretical_se": round(theoretical_se, 4),
        "ratio": round(empirical_sd / theoretical_se, 4),
        "skew_of_means": round(float(stats.skew(sample_means, bias=False)), 4),
        "skew_of_population": round(float(closed["resolution_hours"].skew()), 4),
    }
    Path("outputs/clt.json").write_text(json.dumps(clt_payload, indent=2), encoding="utf-8")


def write_hypothesis_tests(closed: pd.DataFrame) -> None:
    vals = closed["resolution_hours"].to_numpy(dtype=float)
    n = len(vals)
    mean_all = float(np.mean(vals))
    s_all = float(np.std(vals, ddof=1))

    # T1: one-sample t-test vs 24
    t1_stat = float((mean_all - 24.0) / (s_all / np.sqrt(n)))
    t1_df = n - 1
    t1_p = float(2.0 * stats.t.sf(abs(t1_stat), df=t1_df))

    # T2: weekday vs weekend (Welch SE with n1 + n2 - 2 df)
    is_weekday = closed["created_dt"].dt.dayofweek < 5
    w1 = closed.loc[is_weekday, "resolution_hours"].to_numpy(dtype=float)
    w2 = closed.loc[~is_weekday, "resolution_hours"].to_numpy(dtype=float)
    n1, n2 = len(w1), len(w2)
    s1_sq = float(np.var(w1, ddof=1))
    s2_sq = float(np.var(w2, ddof=1))
    t2_stat = float((np.mean(w1) - np.mean(w2)) / np.sqrt(s1_sq / n1 + s2_sq / n2))
    t2_df = n1 + n2 - 2
    t2_p = float(2.0 * stats.t.sf(abs(t2_stat), df=t2_df))

    # T3: paired t-test on agents (hours_before - hours_after)
    agents = pd.read_csv("data/agents.csv")
    diff = (agents["hours_before"] - agents["hours_after"]).to_numpy(dtype=float)
    n_a = len(diff)
    t3_stat = float(np.mean(diff) / (np.std(diff, ddof=1) / np.sqrt(n_a)))
    t3_df = n_a - 1
    t3_p = float(2.0 * stats.t.sf(abs(t3_stat), df=t3_df))

    # T4: one-way ANOVA across metro cities
    metro_df = closed[closed["city"].isin(METRO_CITIES)]
    groups = [
        metro_df.loc[metro_df["city"] == c, "resolution_hours"].to_numpy(dtype=float)
        for c in METRO_CITIES
    ]
    t4_stat, t4_p = stats.f_oneway(*groups)
    t4_df = len(METRO_CITIES) - 1

    # T5: chi-square test of independence (metro city vs channel)
    ct = pd.crosstab(metro_df["city"], metro_df["channel"])
    t5_stat, t5_p, t5_dof, _ = stats.chi2_contingency(ct)

    alpha = 0.05
    rows = [
        {
            "test_id": "T1",
            "description": "One-sample t-test: mean resolution hours vs 24",
            "statistic": round(float(t1_stat), 4),
            "df": int(t1_df),
            "p_value": float(t1_p),
            "decision": "reject_H0" if t1_p < alpha else "fail_to_reject_H0",
        },
        {
            "test_id": "T2",
            "description": "Two-sample Welch SE t-test: weekday vs weekend resolution hours",
            "statistic": round(float(t2_stat), 4),
            "df": int(t2_df),
            "p_value": float(t2_p),
            "decision": "reject_H0" if t2_p < alpha else "fail_to_reject_H0",
        },
        {
            "test_id": "T3",
            "description": "Paired t-test: agent hours_before minus hours_after",
            "statistic": round(float(t3_stat), 4),
            "df": int(t3_df),
            "p_value": float(t3_p),
            "decision": "reject_H0" if t3_p < alpha else "fail_to_reject_H0",
        },
        {
            "test_id": "T4",
            "description": "One-way ANOVA: resolution hours across four metro cities",
            "statistic": round(float(t4_stat), 4),
            "df": int(t4_df),
            "p_value": float(t4_p),
            "decision": "reject_H0" if t4_p < alpha else "fail_to_reject_H0",
        },
        {
            "test_id": "T5",
            "description": "Chi-square independence: metro city vs ticket channel",
            "statistic": round(float(t5_stat), 4),
            "df": int(t5_dof),
            "p_value": float(t5_p),
            "decision": "reject_H0" if t5_p < alpha else "fail_to_reject_H0",
        },
    ]
    with open("outputs/hypothesis_tests.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["test_id", "description", "statistic", "df", "p_value", "decision"]
        )
        writer.writeheader()
        writer.writerows(rows)


def write_intervals_and_error_rates(closed: pd.DataFrame) -> None:
    ci_rows = []
    for city in METRO_CITIES:
        vals = closed.loc[closed["city"] == city, "resolution_hours"].to_numpy(dtype=float)
        n = len(vals)
        mean = float(np.mean(vals))
        se = float(np.std(vals, ddof=1) / np.sqrt(n))
        t_crit = float(stats.t.ppf(0.975, df=n - 1))
        ci_rows.append(
            {
                "city": city,
                "n": int(n),
                "mean": round(mean, 2),
                "ci_low": round(mean - t_crit * se, 2),
                "ci_high": round(mean + t_crit * se, 2),
            }
        )
    with open("outputs/confidence_intervals.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["city", "n", "mean", "ci_low", "ci_high"])
        writer.writeheader()
        writer.writerows(ci_rows)

    base_vals = closed["resolution_hours"].to_numpy(dtype=float)
    base_mean = float(np.mean(base_vals))
    scenarios = [(24, 40), (28, 40), (24, 160), (28, 160)]
    error_rows = []
    n_studies = 2000

    for true_mean, sample_size in scenarios:
        shifted = base_vals + (true_mean - base_mean)
        rng = np.random.default_rng(11)
        t_crit = float(stats.t.ppf(0.975, df=sample_size - 1))
        rejections = 0
        for _ in range(n_studies):
            sample = rng.choice(shifted, size=sample_size, replace=True)
            s_mean = float(np.mean(sample))
            s_sd = float(np.std(sample, ddof=1))
            if s_sd > 0:
                t_stat = abs((s_mean - 24.0) / (s_sd / np.sqrt(sample_size)))
                if t_stat > t_crit:
                    rejections += 1
        error_rows.append(
            {
                "true_mean": true_mean,
                "sample_size": sample_size,
                "rejection_rate": round(rejections / n_studies, 4),
            }
        )

    with open("outputs/error_rates.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["true_mean", "sample_size", "rejection_rate"])
        writer.writeheader()
        writer.writerows(error_rows)


def main() -> None:
    Path("outputs").mkdir(parents=True, exist_ok=True)
    closed = _load_closed_tickets()
    write_descriptives_and_outliers(closed)
    write_sampling_and_clt(closed)
    write_hypothesis_tests(closed)
    write_intervals_and_error_rates(closed)
    print("Part C statistics complete.")


if __name__ == "__main__":
    main()
