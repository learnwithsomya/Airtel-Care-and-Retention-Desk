"""Contract tests for Part C chart functions."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_title_has_a_digit():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_city_bar(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert ax.get_ylim()[0] == 0
    assert ax.get_legend() is None
    plt.close(fig)


def test_resolution_hist_bars_and_title():
    tickets = pd.read_csv("data/clean/tickets.csv")
    fig = chart_resolution_hist(tickets)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    assert len(ax.patches) > 5
    plt.close(fig)


def test_corr_heatmap_title_has_a_digit():
    features = pd.read_csv("outputs/subscriber_features.csv")
    fig = chart_corr_heatmap(features)
    ax = fig.axes[0]
    assert any(ch.isdigit() for ch in ax.get_title())
    plt.close(fig)
