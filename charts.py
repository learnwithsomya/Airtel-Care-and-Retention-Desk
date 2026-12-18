"""Chart builders for Part C (Agg backend, in-memory Figure objects only)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets: pd.DataFrame) -> plt.Figure:
    df = tickets.copy()
    df["res_num"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    df = df[df["res_num"].notna() & df["city"].isin(METRO_CITIES)]
    means = df.groupby("city")["res_num"].mean().reindex(METRO_CITIES)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(means.index, means.values)
    max_val = float(means.max()) if len(means) else 1.0
    ax.set_ylim(0, max_val * 1.15)
    ax.set_ylabel("Mean Resolution Hours")
    ax.set_title(f"Metro Mean Resolution: Peak {max_val:.1f}h in Hyderabad")
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets: pd.DataFrame) -> plt.Figure:
    df = tickets.copy()
    df["res_num"] = pd.to_numeric(df["resolution_hours"], errors="coerce")
    vals = df["res_num"].dropna().to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(vals, bins=25)
    ax.set_xlabel("Resolution Hours")
    ax.set_ylabel("Tickets")
    ax.set_title(f"Resolution Distribution (n={len(vals)}, Mean {np.mean(vals):.1f}h)")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features: pd.DataFrame) -> plt.Figure:
    num_df = features.select_dtypes(include=[np.number])
    corr = num_df.corr().to_numpy(dtype=float)
    cols = list(num_df.columns)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(cols)))
    ax.set_yticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(cols, fontsize=8)
    ax.set_title(f"Feature Correlation Matrix ({len(cols)} Numeric Columns)")
    fig.tight_layout()
    return fig
