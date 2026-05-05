# Text Clustering Project

[中文版 README](README_zh.md)

## Overview

This project provides a complete Jupyter Notebook workflow for embedding English text, reducing its dimensionality, clustering it, and visualizing the results. The pipeline uses `BAAI/bge-large-en-v1.5` to generate text embeddings, then applies UMAP, PCA, HDBSCAN, and KMeans for downstream analysis.

The project reads a CSV file with a text column, preserves the other original columns, and writes a new CSV file with clustering results.

The core logic has been split into standalone Python modules. The notebook only handles configuration and orchestration, which makes the project easier to reuse and maintain.

## Project Structure

```text
project/
├── clustering.ipynb
├── requirements.txt
├── README.md
├── README_zh.md
├── text_clustering/
│   ├── __init__.py
│   ├── data_utils.py
│   ├── embeddings.py
│   ├── reduction.py
│   ├── clustering_methods.py
│   ├── visualization.py
│   └── pipeline.py
├── embeddings_cache.npy      # auto-generated
└── output_with_clusters.csv  # auto-generated
```

## Installation

1. Create a dedicated Python virtual environment if possible.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. On the first run, `sentence-transformers` will automatically download the `BAAI/bge-large-en-v1.5` model, so make sure network access is available.

## How to Use

1. Open `clustering.ipynb`.
2. Edit only the top configuration cell and set:
   - `csv_path`: path to the input CSV file
   - `text_column`: name of the column that contains English text
   - `k`: number of clusters for KMeans, default `10`
3. Run the notebook from top to bottom.

The notebook will automatically:
- load the CSV
- check and clean missing text values
- generate text embeddings
- save or reuse `embeddings_cache.npy`
- apply 50D UMAP for clustering input
- generate PCA 2D and UMAP 2D visualizations
- run HDBSCAN and KMeans clustering
- export the output CSV and PNG plots

## Output Files

- `output_with_clusters.csv`: the original CSV with an added `cluster_label` column.
- `embeddings_cache.npy`: cached text embeddings. If the input text has not changed, the next run will reuse the cache and skip recomputation.
- `pca_cluster_scatter.png`: PCA 2D cluster scatter plot.
- `umap_cluster_scatter.png`: UMAP 2D cluster scatter plot.
- `cluster_size_distribution.png`: bar chart showing the number of samples in each cluster.
- `hdbscan_condensed_tree.png`: optional HDBSCAN condensed tree plot.

## Algorithms and Tools

### 1. Text Embedding: BAAI/bge-large-en-v1.5

BGE (BAAI General Embedding) is a strong bilingual embedding model, and the `large-en-v1.5` checkpoint is optimized for English.

- **Principle**: It uses a Transformer architecture to encode text into a 768-dimensional semantic vector. Each dimension captures part of the text's meaning.
- **Use case**: Converts unstructured natural language into dense vectors that machines can process directly.
- **Advantages**:
  - Captures deeper semantic similarity than traditional word-frequency approaches such as TF-IDF
  - Places semantically similar texts close to each other in vector space, which helps clustering
  - Handles long text and more complex semantic relationships well

### 2. Dimensionality Reduction: UMAP and PCA

#### UMAP (Uniform Manifold Approximation and Projection) - used for clustering input and 2D visualization

**50D UMAP** for clustering input
- **Principle**: Preserves local and global neighborhood structure by constructing a graph of nearby points in high-dimensional space and optimizing a low-dimensional embedding that preserves that structure.
- **Use case**: Provides a lower-dimensional representation that keeps enough structure for clustering.
- **Advantages**: Compared with methods such as t-SNE, UMAP is usually faster and more stable on larger datasets.

**2D UMAP** for visualization
- **Use case**: Projects the embeddings onto a 2D plane for intuitive inspection.
- **Characteristics**: Usually preserves cluster boundaries and local structure better than PCA.

#### PCA (Principal Component Analysis) - used for 2D visualization

- **Principle**: Applies a linear transformation that projects data onto directions of maximum variance. The first principal component captures the greatest variance, the second is orthogonal to the first and captures the next greatest variance, and so on.
- **Use case**: A fast linear reduction method that is also useful for visualization.
- **Characteristics**:
  - Fully unsupervised and requires no parameter tuning
  - Very fast and suitable for quick exploration
  - Preserves global variance, but not local neighborhood structure as well as UMAP

### 3. Clustering: HDBSCAN and KMeans

#### HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise) - primary clustering method

- **Principle**: A density-based hierarchical clustering method. It first builds a notion of neighborhood density and then extracts stable clusters from the hierarchy.
- **Use case**: Automatically discovers clusters of arbitrary shape while identifying noise points.
- **Advantages**:
  - **Automatic cluster count**: no need to specify the number of clusters in advance
  - **Noise detection**: isolated points are marked as noise with label `-1`
  - **Arbitrary shapes**: does not assume spherical clusters
  - **Low tuning burden**: mainly needs `min_cluster_size`
- **Output**:
  - Cluster labels starting from `0`
  - Noise points labeled `-1`
  - Cluster stability information

#### KMeans - secondary clustering method

- **Principle**: Repeatedly minimizes the squared distance between points and their assigned cluster centroids until convergence.
- **Use case**: Provides a comparison baseline and helps illustrate how the data would be partitioned with a fixed cluster count.
- **Characteristics**:
  - **Requires a predefined cluster count**: `k` must be chosen in advance
  - **Fast and efficient**: suitable for large datasets
  - **Assumes spherical clusters**: tends to work best when clusters are compact and similar in size
  - **No noise handling**: all points are forced into one of the clusters
- **Role in this project**:
  - When the user sets `k`, KMeans is run as a reference method
  - It allows comparison between a fixed-cluster approach and an automatic clustering approach
  - The final output CSV still uses the HDBSCAN labels

### 4. Caching

- **Location**: `embeddings_cache.npy`
- **Contents**: the 768D embeddings plus metadata such as model name, text column name, source text hash, and row count
- **Invalidation conditions**:
  - the CSV content changes
  - the text column name changes
  - the model name changes
- **Reuse condition**: if none of the above change, the next run loads the cache directly and skips the expensive embedding step

## What the Visualizations Mean

- **PCA 2D scatter plot**:
  - Shows how the texts are distributed after PCA projection into 2D
  - It is a linear projection, so it is fast but loses more information
  - Useful for a quick overview of overall separation

- **UMAP 2D scatter plot**:
  - Shows the local neighborhood structure after UMAP projection into 2D
  - It is a nonlinear projection and usually preserves structure better
  - Often makes cluster shapes and boundaries clearer than PCA
  - This is the plot to inspect first

- **Cluster size distribution bar chart**:
  - The x-axis shows cluster labels (`-1` means noise)
  - The y-axis shows the number of samples in each cluster
  - Useful for spotting dominant clusters, long-tail clusters, and the noise ratio
  - If most points are labeled as noise, the data may not be well suited for density clustering or the parameters may need adjustment

- **HDBSCAN condensed tree plot**:
  - Shows the hierarchical structure of HDBSCAN
  - Tree nodes represent intermediate cluster states
  - Tree height reflects cluster density and stability
  - Useful for diagnosing why some points were labeled as noise or why clusters were merged or split

## Notes

- The first run will download the model, which is expected to take some time.
- Embeddings are cached in `embeddings_cache.npy`; as long as the input text does not change, later runs will reuse the cache.
- Missing values or blank text will trigger a warning and be excluded from clustering.
- HDBSCAN automatically determines the number of clusters, and noise points are labeled as `-1`.
- KMeans is only a secondary comparison result and is not written to the final output CSV.
- If the dataset is large, UMAP and HDBSCAN may take some time to finish.

## License

This project is licensed under a custom non-commercial license. See [LICENSE](LICENSE) for the full text.
