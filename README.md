
# WINE CULTIVAR CLUSTERING USING HIERARCHICAL CLUSTERING

## Project Overview

This project implements Hierarchical Clustering, an unsupervised machine learning algorithm, to group wines based on their chemical characteristics.

The project uses the Wine Recognition Dataset provided by Scikit-learn. Agglomerative Hierarchical Clustering is applied to identify groups of wines with similar chemical properties.

Dendrogram visualization is used to understand the hierarchical relationships between data points, while PCA is used to visualize the clusters in two dimensions.

## Objectives

- Understand the concept of Hierarchical Clustering.
- Explore and analyze the Wine Recognition Dataset.
- Perform data preprocessing and feature scaling.
- Generate a dendrogram to understand cluster formation.
- Apply Agglomerative Hierarchical Clustering.
- Find a suitable number of clusters using Silhouette Score.
- Visualize clusters using Principal Component Analysis (PCA).
- Evaluate clustering performance using different metrics.
- Compare generated clusters with actual wine classes.

## Dataset Information

**Dataset Name:** Wine Recognition Dataset

**Source:** Scikit-learn

The dataset contains 178 wine samples with 13 numerical features representing the chemical properties of wine.

### Features Used

1. Alcohol
2. Malic Acid
3. Ash
4. Alcalinity of Ash
5. Magnesium
6. Total Phenols
7. Flavanoids
8. Nonflavanoid Phenols
9. Proanthocyanins
10. Color Intensity
11. Hue
12. OD280/OD315 of Diluted Wines
13. Proline

**Number of Records:** 178

**Number of Features:** 13

**Number of Actual Classes:** 3

## Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy

## Machine Learning Algorithm

### Agglomerative Hierarchical Clustering

Agglomerative Hierarchical Clustering is an unsupervised machine learning algorithm that follows a bottom-up approach.

Initially, every data point is considered an individual cluster. The algorithm repeatedly combines the closest clusters until the required number of clusters is obtained.

### Linkage Method

**Ward Linkage**

Ward linkage merges clusters by minimizing the increase in within-cluster variance.

### Distance Metric

**Euclidean Distance**

Euclidean distance measures the straight-line distance between two data points.

## Project Workflow

1. Import required libraries.
2. Load the Wine Recognition Dataset.
3. Explore the dataset using Pandas.
4. Check missing values and duplicate records.
5. Perform Exploratory Data Analysis (EDA).
6. Visualize feature distributions.
7. Generate a correlation heatmap.
8. Perform feature scaling using StandardScaler.
9. Generate a hierarchical clustering dendrogram.
10. Find a suitable number of clusters using Silhouette Score.
11. Apply Agglomerative Hierarchical Clustering.
12. Reduce dimensions using PCA.
13. Visualize the generated clusters.
14. Analyze cluster characteristics.
15. Evaluate the clustering model.
16. Compare actual wine classes with generated clusters.
17. Save the final results.

## Data Preprocessing

The following preprocessing techniques are used:

- Checking missing values.
- Checking duplicate records.
- Feature scaling using StandardScaler.
- Separating actual class labels from input features.

StandardScaler is used because the dataset features have different numerical ranges. Scaling ensures that features with larger values do not dominate the distance calculations.

## Dimensionality Reduction

**Principal Component Analysis (PCA)** is used to reduce the 13-dimensional dataset into two principal components.

This makes it possible to visualize the generated clusters using a two-dimensional scatter plot.

## Model Evaluation

The following evaluation metrics are used:

### 1. Silhouette Score

Measures how well data points fit within their assigned clusters compared to other clusters.

A score closer to +1 generally indicates better-defined clusters.

### 2. Davies-Bouldin Index

Measures the similarity between clusters.

A lower Davies-Bouldin score generally indicates better cluster separation.

### 3. Adjusted Rand Index (ARI)

Measures the similarity between the generated clusters and actual wine class labels.

A higher ARI indicates better agreement between the clustering results and actual classes.

## Visualizations

The project generates the following visualizations:

1. Feature Distribution Histograms
2. Correlation Heatmap
3. Hierarchical Clustering Dendrogram
4. Optimal Number of Clusters Graph
5. Wine Clusters Using PCA
6. Actual Wine Classes vs Clusters Heatmap

## Project Files

- `hierarchical_clustering.py` - Complete implementation of the project.
- `requirements.txt` - Required Python libraries.
- `feature_distributions.png` - Distribution of dataset features.
- `correlation_heatmap.png` - Correlation between features.
- `dendrogram.png` - Hierarchical clustering dendrogram.
- `optimal_clusters.png` - Silhouette score comparison.
- `wine_clusters.png` - Cluster visualization using PCA.
- `class_cluster_comparison.png` - Comparison of actual classes and generated clusters.
- `wine_clustering_results.csv` - Final dataset with cluster labels.
- `cluster_summary.csv` - Average feature values for each cluster.
- `class_cluster_comparison.csv` - Actual class and cluster comparison.

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd WINE-CULTIVAR-CLUSTERING
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Project

```bash
python hierarchical_clustering.py
```

## Requirements

The project requires the following Python libraries:

```text
numpy
pandas
matplotlib
seaborn
scikit-learn
scipy
```

## Learning Outcomes

Through this project, I learned:

- The fundamentals of unsupervised machine learning.
- How Hierarchical Clustering works.
- The difference between agglomerative and divisive clustering.
- How to interpret a dendrogram.
- The importance of distance metrics and linkage methods.
- How to perform feature scaling.
- How PCA helps in data visualization.
- How to evaluate clustering performance.
- How to compare clustering results with actual class labels.

## Conclusion

This project demonstrates the application of Agglomerative Hierarchical Clustering on the Wine Recognition Dataset.

The algorithm groups wine samples based on their chemical characteristics without using actual class labels during training.

Dendrograms help understand the hierarchical structure of the data, while PCA provides a visual representation of the generated clusters.

The project provides practical experience in unsupervised machine learning, data preprocessing, clustering, visualization, and model evaluation.

---
## Author

Tanvi

---

**If you like my work, give this repository a star!**
