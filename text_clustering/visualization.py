from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import seaborn as sns


def build_label_palette(labels: np.ndarray, palette: str = "tab20") -> dict[int, object]:
    unique_labels = sorted(int(label) for label in np.unique(labels))
    cluster_labels = [label for label in unique_labels if label != -1]
    color_cycle = sns.color_palette(palette, n_colors=max(1, len(cluster_labels)))
    mapping: dict[int, object] = {}
    color_index = 0
    for label in unique_labels:
        if label == -1:
            mapping[label] = "#9e9e9e"
        else:
            mapping[label] = color_cycle[color_index % len(color_cycle)]
            color_index += 1
    return mapping


def save_scatter_plot(
    xy: np.ndarray,
    labels: np.ndarray,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    output_path: Path,
    palette_name: str,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    label_palette = build_label_palette(labels, palette_name)
    fig, ax = plt.subplots(figsize=(10, 8))
    colors = [label_palette[int(label)] for label in labels]
    ax.scatter(xy[:, 0], xy[:, 1], c=colors, s=22, alpha=0.85, linewidths=0)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    handles = []
    legend_labels = []
    for label in sorted(label_palette.keys()):
        color = label_palette[label]
        marker = Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=8)
        handles.append(marker)
        legend_labels.append("Noise (-1)" if label == -1 else f"Cluster {label}")
    ax.legend(handles, legend_labels, title="Cluster", bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_cluster_size_plot(labels: np.ndarray, *, output_path: Path, palette_name: str) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    counts = pd.Series(labels.astype(int)).value_counts().sort_index()
    label_palette = build_label_palette(counts.index.to_numpy(), palette_name)
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(
        ["Noise" if label == -1 else str(label) for label in counts.index],
        counts.values,
        color=[label_palette[int(label)] for label in counts.index],
    )
    ax.set_title("Cluster Size Distribution")
    ax.set_xlabel("Cluster Label")
    ax.set_ylabel("Number of Samples")
    ax.bar_label(bars, padding=3, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)
    return output_path


def save_condensed_tree_plot(clusterer, *, output_path: Path) -> Path | None:
    if clusterer is None:
        return None

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tree_axes = clusterer.condensed_tree_.plot(select_clusters=True)
        fig = getattr(tree_axes, "figure", None) or plt.gcf()
        if hasattr(tree_axes, "set_title"):
            tree_axes.set_title("HDBSCAN Condensed Tree")
        fig.tight_layout()
        fig.savefig(output_path)
        plt.close(fig)
        return output_path
    except Exception as exc:
        print(f"Warning: failed to save HDBSCAN condensed tree plot: {exc}")
        return None
