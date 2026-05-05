from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from .clustering_methods import run_hdbscan, run_kmeans
from .data_utils import export_labeled_csv, load_input_csv, prepare_text_dataframe
from .embeddings import encode_texts_with_cache
from .reduction import reduce_pca_2d, reduce_umap_2d, reduce_umap_50d
from .visualization import save_cluster_size_plot, save_condensed_tree_plot, save_scatter_plot


def configure_plotting() -> None:
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.bbox": "tight",
            "axes.titlesize": 14,
            "axes.labelsize": 12,
            "legend.fontsize": 9,
        }
    )


def run_pipeline(
    *,
    csv_path: Path,
    text_column: str,
    k: int = 10,
    model_name: str = "BAAI/bge-large-en-v1.5",
    cache_path: Path = Path("embeddings_cache.npy"),
    output_csv_path: Path = Path("output_with_clusters.csv"),
    pca_plot_path: Path = Path("pca_cluster_scatter.png"),
    umap_plot_path: Path = Path("umap_cluster_scatter.png"),
    cluster_size_plot_path: Path = Path("cluster_size_distribution.png"),
    condensed_tree_plot_path: Path = Path("hdbscan_condensed_tree.png"),
    random_state: int = 42,
    palette_name: str = "tab20",
) -> dict[str, object]:
    configure_plotting()

    print("[1/7] Loading CSV...")
    original_df = load_input_csv(csv_path)
    print(f"Loaded {len(original_df):,} rows and {len(original_df.columns):,} columns.")

    working_df, valid_df, texts = prepare_text_dataframe(original_df, text_column)
    print(f"Rows used for clustering: {len(valid_df):,}")

    print("[2/7] Encoding text with cache logic...")
    embeddings = encode_texts_with_cache(
        texts,
        model_name=model_name,
        text_column=text_column,
        cache_path=cache_path,
    )
    print(f"Embedding matrix shape: {embeddings.shape}")

    print("[3/7] Running dimensionality reduction...")
    embedding_50d = reduce_umap_50d(embeddings, random_state=random_state)
    embedding_pca_2d = reduce_pca_2d(embeddings)
    embedding_umap_2d = reduce_umap_2d(embeddings, random_state=random_state)
    print(f"UMAP 50D shape: {embedding_50d.shape}")
    print(f"PCA 2D shape: {embedding_pca_2d.shape}")
    print(f"UMAP 2D shape: {embedding_umap_2d.shape}")

    print("[4/7] Clustering with HDBSCAN and KMeans...")
    hdbscan_labels, clusterer = run_hdbscan(embedding_50d, len(valid_df), random_state=random_state)
    if k < 1:
        raise ValueError("k must be at least 1 for KMeans.")

    effective_k = min(k, len(valid_df))
    if effective_k != k:
        warnings.warn(
            f"Adjusted KMeans k from {k} to {effective_k} because only {len(valid_df)} valid rows are available.",
            UserWarning,
        )

    kmeans_labels, _ = run_kmeans(embedding_50d, k=effective_k, random_state=random_state)
    valid_df["cluster_label"] = hdbscan_labels.astype(int)
    valid_df["kmeans_label"] = kmeans_labels.astype(int)
    print("HDBSCAN cluster counts (including noise):")
    print(valid_df["cluster_label"].value_counts().sort_index())
    print()
    print("KMeans cluster counts:")
    print(valid_df["kmeans_label"].value_counts().sort_index())

    print("[5/7] Generating visualizations...")
    save_scatter_plot(
        embedding_pca_2d,
        hdbscan_labels,
        title="PCA 2D Scatter Plot Colored by HDBSCAN Cluster Label",
        xlabel="PCA Dimension 1",
        ylabel="PCA Dimension 2",
        output_path=pca_plot_path,
        palette_name=palette_name,
    )
    save_scatter_plot(
        embedding_umap_2d,
        hdbscan_labels,
        title="UMAP 2D Scatter Plot Colored by HDBSCAN Cluster Label",
        xlabel="UMAP Dimension 1",
        ylabel="UMAP Dimension 2",
        output_path=umap_plot_path,
        palette_name=palette_name,
    )
    save_cluster_size_plot(hdbscan_labels, output_path=cluster_size_plot_path, palette_name=palette_name)
    condensed_tree_result = save_condensed_tree_plot(clusterer, output_path=condensed_tree_plot_path)

    print("[6/7] Exporting labeled CSV...")
    export_labeled_csv(original_df, valid_df, output_csv_path)
    print(f"Saved {output_csv_path}")

    print("[7/7] Notebook run complete.")

    artifacts = {
        "embeddings_cache": cache_path,
        "output_csv": output_csv_path,
        "pca_plot": pca_plot_path,
        "umap_plot": umap_plot_path,
        "cluster_size_plot": cluster_size_plot_path,
        "condensed_tree_plot": condensed_tree_result,
    }
    for artifact in artifacts.values():
        if artifact is not None and Path(artifact).exists():
            print(f"- {artifact}")

    return {
        "working_df": working_df,
        "valid_df": valid_df,
        "embeddings": embeddings,
        "embedding_50d": embedding_50d,
        "embedding_pca_2d": embedding_pca_2d,
        "embedding_umap_2d": embedding_umap_2d,
        "hdbscan_labels": hdbscan_labels,
        "kmeans_labels": kmeans_labels,
        "artifacts": artifacts,
    }
