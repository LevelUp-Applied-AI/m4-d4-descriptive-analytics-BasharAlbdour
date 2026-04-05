"""Core Skills Drill — Descriptive Analytics

Compute summary statistics, plot distributions, and create a correlation
heatmap for the sample sales dataset.

Usage:
    python drill_eda.py
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


def compute_summary(df):
    """Compute summary statistics for all numeric columns.

    Args:
        df: pandas DataFrame with at least some numeric columns

    Returns:
        DataFrame containing count, mean, median, std, min, max
        for each numeric column. Save the result to output/summary.csv.
    """
    numeric_cols = df.select_dtypes("number")
    summary = numeric_cols.agg(["count", "mean", "median", "std", "min", "max"])
    summary.to_csv("output/summary.csv")

    return summary


def plot_distributions(df, columns, output_path):
    """Create a 2x2 subplot figure with histograms for the specified columns.

    Args:
        df: pandas DataFrame
        columns: list of 4 column names to plot (use numeric columns)
        output_path: file path to save the figure (e.g., 'output/distributions.png')

    Returns:
        None — saves the figure to output_path
    """
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    ax = ax.flatten()
    for i, col in enumerate(columns):
        sns.histplot(data=df, x=col, kde=True, ax=ax[i], color="blue")
        ax[i].set_title(f"Distribution of {col}")
        ax[i].set_xlabel(col)
        ax[i].set_ylabel("Frequency")
    plt.suptitle("Distributions of Selected Columns", fontsize=16)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_correlation(df, output_path):
    """Compute Pearson correlation matrix and visualize as a heatmap.

    Args:
        df: pandas DataFrame with numeric columns
        output_path: file path to save the figure (e.g., 'output/correlation.png')

    Returns:
        None — saves the figure to output_path
    """
    corr_matrix = df.select_dtypes("number").corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main():
    """Load data, compute summary, and generate all plots."""
    os.makedirs("output", exist_ok=True)
    df = pd.read_csv("data/sample_sales.csv")
    print(f"Loaded dataset: {df.shape[0]} rows x {df.shape[1]} columns\n")

    df["revenue"] = df["quantity"] * df["unit_price"]
    df["revenue_per_unit"] = df["revenue"] / df["quantity"]

    summary = compute_summary(df)
    print(summary, "\n")

    Columns_Distribution = ["quantity", "unit_price", "revenue", "revenue_per_unit"]
    plot_distributions(df, Columns_Distribution, "output/distributions.png")

    plot_correlation(df, "output/correlation.png")

    print("All plots are saved to output")


if __name__ == "__main__":
    main()
