import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_wine
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import(
    silhouette_score,
    davies_bouldin_score,
    adjusted_rand_score,
    confusion_matrix
)
from scipy.cluster.hierarchy import dendrogram,linkage

wine=load_wine()
df=pd.DataFrame(
    wine.data,
    columns=wine.feature_names
)
actual_labels=wine.target
print("="*60)
print("WINE DATASET")
print("="*60)
print("\nFirst Five Records:")
print(df.head())
print("\nDataset Shape:")
print(df.shape)
print("\nDataset Information:")
df.info()
print("\nStatistical Summary:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nDuplicate Records:")
print(df.duplicated().sum())

df.hist(
    figsize=(15,12),
    bins=20,
    edgecolor='black'
)
plt.suptitle("WINE DATASET FEATURE DISTRIBUTIONS")
plt.tight_layout()
plt.show()


plt.figure(figsize=(13,9))
sns.heatmap(
    df.corr(),
    cmap='coolwarm',
    annot=True,
    fmt='.2f'
)
plt.title("WINE DATASET CORRELATION HEATMAP")
plt.tight_layout()
plt.show()


scaler=StandardScaler()
X_scaled=scaler.fit_transform(df)
print("Scaled Dataset Shape:")
print(X_scaled.shape)

linked=linkage(
    X_scaled,
    method='ward'
)
plt.figure(figsize=(14,7))
dendrogram(
    linked,
    truncate_mode='lastp',
    p=30
)
plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Merged Clusters")
plt.ylabel("Ward Linkage Distance")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


from sklearn.metrics import silhouette_score
silhouette_scores=[]
cluster_range=range(2,8)
for k in cluster_range:
    temp_model=AgglomerativeClustering(
        n_clusters=k,
        metric='euclidean',
        linkage='ward'
    )
    temp_labels=temp_model.fit_predict(X_scaled)
    score=silhouette_score(
        X_scaled,
        temp_labels
    )
    silhouette_scores.append(score)
    print(
        f"Clusters:{k},"
        f"silhouette_score:{score:.4f}"
)
plt.figure(figsize=(8,5))
plt.plot(
    list(cluster_range),
    silhouette_scores,
    marker='o'
)
plt.title("Finding Optimal Number of Clusters")
plt.xlabel("Number of Clusters")
plt.ylabel("silhouette_score")
plt.xticks(list(cluster_range))
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


best_k=list(cluster_range)[
    np.argmax(silhouette_scores)
    ]
print("\nBest Number of Clusters:",best_k)

model=AgglomerativeClustering(
    n_clusters=best_k,
    metric='euclidean',
    linkage='ward'
)
clusters=model.fit_predict(X_scaled)
df['Cluster']=clusters
print("Cluster Distribution:")
print(
    df['Cluster'].value_counts().sort_index()
)


pca=PCA(n_components=2)
X_pca=pca.fit_transform(X_scaled)
pca_df=pd.DataFrame(
    X_pca,
    columns=['PCA1','PCA2']
)
pca_df['Cluster']=clusters


plt.figure(figsize=(9,6))
sns.scatterplot(
    data=pca_df,
    x='PCA1',
    y='PCA2',
    hue='Cluster',
    palette='viridis',
    s=80
)
plt.title("Wine Clusters Using PCA")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.legend(title="Cluster")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


df['Actual_Class']=actual_labels
cluster_summary=df.groupby('Cluster').mean(numeric_only=True)
print("Cluster Summary")
print(cluster_summary.round(2))


silhouette=silhouette_score(
    X_scaled,
    clusters)
davies_bouldin=davies_bouldin_score(
    X_scaled,
    clusters )
ari=adjusted_rand_score(
    actual_labels,
    clusters
)
print("=" * 60)
print("MODEL EVALUATION")
print("=" * 60)
print("Silhouette Score:", round(silhouette, 4))
print("Davies-Bouldin Score:", round(davies_bouldin, 4))
print("Adjusted Rand Index:", round(ari, 4))


comparison=pd.crosstab(
    df['Actual_Class'],
    df['Cluster'],
    rownames=['Actual Class'],
    colnames=['Predicted Cluster']
)
print("Actual Class vs Cluster Comparison:")
print(comparison)


plt.figure(figsize=(8,6))
sns.heatmap(
    comparison,
    annot=True,
    fmt='d',
    cmap='Blues'
)
plt.title("Actual Wine Classes vs Clusters")
plt.tight_layout()
plt.show()
