# User Segmentation with KMeans Clustering

## 📊 Project Overview
This project demonstrates **KMeans clustering** for user segmentation in a practical application context. It's designed for academic purposes to understand how KMeans works, its strengths, and its limitations.

### Business Problem
An app wants to segment its users into distinct groups to:
- Tailor marketing campaigns
- Identify power users for beta testing
- Detect at-risk users who may churn
- Personalize user experience

## 🎯 Features Used for Clustering

We use 4 behavioral metrics to segment users:

1. **Sessions per Week**: How often users open the app
2. **Average Session Length**: How long users spend per session (minutes)
3. **Number of Actions**: Total actions performed (clicks, swipes, etc.)
4. **Days Since Last Activity**: Recency of engagement

## 🔍 Expected Clusters

The algorithm should identify 3-6 distinct user segments:

- **New Users**: Low activity, recent signup
- **Regular Users**: Moderate engagement, consistent usage
- **Power Users**: High activity, long sessions, frequent use
- **At-Risk Users**: Previously active but haven't returned recently
- **Casual Users**: Sporadic, light usage

## 🤖 Why KMeans?

### Advantages ✅
- **Fast**: Scales well to large datasets
- **Simple**: Easy to implement and interpret
- **Efficient**: Low computational cost

### Limitations ⚠️
1. **Must choose K**: You need to decide the number of clusters beforehand
2. **Spherical clusters**: Assumes clusters are round and similar in size
3. **Sensitive to outliers**: Extreme values can distort cluster centers
4. **Initialization matters**: Different random starts can give different results
5. **Scale dependent**: Features must be normalized

## 📁 Project Structure

```
.
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── data/                      # Generated datasets
│   └── user_data.csv
├── generate_data.py           # Create synthetic user data
├── clustering.py              # Main KMeans implementation
├── visualize.py               # Cluster visualization
└── results/                   # Output plots and analysis
    ├── elbow_curve.png
    ├── clusters_2d.png
    └── cluster_profiles.png
```

## 🚀 Getting Started

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Generate Synthetic Data
```bash
python generate_data.py
```
This creates realistic user behavior data with ~1000 users.

### 3. Run Clustering
```bash
python clustering.py
```
This will:
- Normalize the features
- Find optimal K using the elbow method
- Fit KMeans and assign cluster labels
- Save results to `data/user_clusters.csv`

### 4. Visualize Results
```bash
python visualize.py
```
Creates plots showing cluster distribution and characteristics.

## 📚 Learning Objectives

After working through this project, you should understand:

1. **Preprocessing**: Why feature scaling is critical for KMeans
2. **Choosing K**: How to use the elbow method and silhouette scores
3. **Cluster interpretation**: How to profile and name clusters
4. **Limitations**: Why KMeans struggles with non-spherical or varying-size clusters
5. **Business value**: How clustering informs business decisions

## 🔬 Experiment Ideas

Try these modifications to deepen your understanding:

- Change K from 3 to 6 and observe cluster quality
- Remove feature scaling and see how it affects results
- Add outliers (super users with 100+ sessions) and watch clusters shift
- Compare with DBSCAN or Hierarchical clustering
- Use different distance metrics

## 📖 Key Concepts

### The Elbow Method
Plot inertia (sum of squared distances to centroids) vs K. The "elbow" point suggests optimal K.

### Inertia
Lower is better, but it always decreases with more clusters. Balance between simplicity and fit.

### Silhouette Score
Measures how similar a point is to its own cluster vs other clusters. Range: [-1, 1], higher is better.

---

**Note**: This is a simplified academic example. Real-world segmentation would include A/B testing, business validation, and continuous monitoring.
