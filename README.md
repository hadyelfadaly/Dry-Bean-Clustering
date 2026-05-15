# Dry Bean Variety Clustering

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)

## Motivation & Project Overview

Sorting dry beans by variety is traditionally done manually — a slow and error-prone process. This project explores whether unsupervised clustering algorithms can automatically separate bean varieties based purely on geometric shape features extracted from bean images, with no labels provided during training.

The dataset is the UCI Dry Bean Dataset — 13,611 samples across 7 varieties, each described by 16 continuous measurements (area, perimeter, axis lengths, eccentricity, roundness, etc.). Both K-Means and DBSCAN were applied and evaluated against ground truth labels using Recall.

## Questions & Challenges Addressed

- Does the dataset actually have cluster structure, or are points randomly scattered? (Hopkins Statistic)
- How many clusters should K-Means use when the ground truth has 7 classes but the elbow curve has no sharp bend?
- How do you tune DBSCAN parameters in 16-dimensional space when automated knee detection fails due to the curse of dimensionality?
- How do you evaluate clustering quality both intrinsically (Silhouette) and extrinsically (Recall against ground truth labels)?

## Methodology

### 1. Preprocessing

- **Outlier Removal**: Box plots revealed high-end outliers across all 16 features, likely from image segmentation errors. IQR fencing was applied per feature, reducing the dataset from 13,611 → 10,344 rows.
- **Deduplication**: Duplicate rows were dropped after outlier removal.
- **Feature Scaling**: StandardScaler was applied to bring all features to zero mean and unit variance, ensuring no single measurement dominates distance calculations.

### 2. Clustering Tendency — Hopkins Statistic

Before running any algorithm, the Hopkins Statistic was computed from scratch to confirm that real cluster structure exists in the data. H = 0.8963 (threshold > 0.75), confirming strong clustering tendency and validating that K-Means and DBSCAN are appropriate to apply.

```python
def hopkins_statistic(X, sample_ratio=0.1):
    n, d = X.shape
    m = int(sample_ratio * n)
    sample_X = X[np.random.choice(n, size=m, replace=False)]
    random_pts = np.random.uniform(low=X.min(axis=0), high=X.max(axis=0), size=(m, d))
    W = NearestNeighbors(n_neighbors=2).fit(X).kneighbors(sample_X)[0][:, 1]
    U = NearestNeighbors(n_neighbors=1).fit(X).kneighbors(random_pts)[0][:, 0]
    return np.sum(U) / (np.sum(U) + np.sum(W))
```

### 3. K Assessment (K-Means)

Three methods were used to estimate the optimal K:

| Method | Suggested K | Note |
|---|---|---|
| Empirical Formula (√n/2) | 72 | Too large — used as theoretical upper bound only |
| Elbow Method (WCSS) | 5 – 7 | Gradual flattening, no sharp elbow |
| Silhouette Cross-Validation | 4 – 6 | Stable plateau in this range |
| **Final Choice** | **7** | Matches ground truth (7 real varieties), enables extrinsic evaluation |

### 4. K-Means Clustering

K-Means was run with K=7. PCA was used to reduce the 16-dimensional space to 2 components for visualization only — all clustering was performed on the full scaled features.

**Results:**

| Metric | Value | Interpretation |
|---|---|---|
| Silhouette Score | 0.246 | Moderate overlap — expected given similar bean shapes |
| Recall | **0.859** | 85.9% of beans matched their real variety label |
| Noise Points | 0 | Every point assigned to a cluster |

SIRA split across two clusters due to high within-variety variance. BOMBAY partially overlapped with HOROZ at the boundary. The remaining 5 varieties separated cleanly.

### 5. DBSCAN Clustering

DBSCAN was tuned via systematic grid search across `min_samples` values (17–21) and `eps` values (1.0–1.8). Automated knee detection on the k-distance graph failed in 16D space — distances converge due to the curse of dimensionality, producing no sharp elbow. `eps` was therefore selected manually.

**Optimal configuration:** `min_samples=18`, `eps=1.0`

**Results:**

| Metric | Value | Interpretation |
|---|---|---|
| Silhouette Score | 0.43 | Higher than K-Means — denser, more compact clusters |
| Recall | 0.59 | Lower than K-Means — 15.5% of points labelled as noise |
| Clusters Found | 5 | Could not recover all 7 varieties |
| Noise Points | ~15.5% | Trade-off for higher cluster compactness |

## Key Findings

- **K-Means outperforms DBSCAN on Recall** (0.859 vs 0.59) — better at recovering all 7 varieties.
- **DBSCAN achieves a higher Silhouette Score** (0.43 vs 0.246) — its clusters are denser and more compact, but it pays for this with noise rejection and fewer clusters found.
- **Hopkins H = 0.8963** confirms the data has real cluster structure before any algorithm is run — a step most clustering analyses skip.
- **Curse of dimensionality** makes automated DBSCAN parameter selection unreliable in 16D — manual grid search is necessary.

## Repository Structure

```
dry-bean-clustering/
├── Data/
│   └── Dry_Bean_Dataset.xlsx
├── notebook.ipynb
└── README.md
```

## How to Run

### Prerequisites

- Python 3
- Jupyter Notebook

### 1. Clone the repository

```bash
git clone https://github.com/HozayfaAshraf/dry-bean-clustering.git
cd dry-bean-clustering
```

### 2. Install dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn openpyxl jupyter
```

### 3. Launch the notebook

```bash
jupyter notebook notebook.ipynb
```

## Dataset

[UCI Dry Bean Dataset](https://archive.ics.uci.edu/dataset/602/dry+bean+dataset) — 13,611 samples, 7 varieties, 16 geometric features.

> Koklu, M. and Ozkan, I.A. (2020). Multiclass Classification of Dry Beans Using Computer Vision and Machine Learning Techniques. Computers and Electronics in Agriculture, 174, 105507.

## Team Members

- Hady El Fadaly - [Github Profile](https://github.com/hadyelfadaly)
- Yassin Mohy Eldin - [Github Profile](https://github.com/Yassin-Mohy)
- Ibrahim Wael El Noty - [Github Profile](https://github.com/ibrahimelnouty)