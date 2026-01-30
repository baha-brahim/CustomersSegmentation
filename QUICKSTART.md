# KMeans User Segmentation - Quick Start Guide

## 🚀 Run the Complete Analysis

Follow these 3 simple steps:

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate Data
```bash
python generate_data.py
```
This creates `data/user_data.csv` with 1000 synthetic users.

### Step 3: Run Clustering
```bash
python clustering.py
```
This performs KMeans clustering and saves results to `results/`.

### Step 4: Visualize Results
```bash
python visualize.py
```
Creates multiple plots in the `results/` folder.

---

## 📊 What You'll Get

### Generated Files
- `data/user_data.csv` - Raw user behavior data
- `results/user_clusters.csv` - Users with assigned cluster labels
- `results/cluster_profiles.csv` - Summary statistics for each cluster
- `results/elbow_curve.png` - Plot to determine optimal K
- `results/clusters_2d.png` - 2D visualization of clusters
- `results/feature_distributions.png` - Box plots by cluster
- `results/cluster_profiles_radar.png` - Radar chart of characteristics
- `results/cluster_sizes.png` - Cluster size comparison
- `results/cluster_heatmap.png` - Feature heatmap

---

## 🎓 Learning Path

### For Beginners
1. Read the main [README.md](README.md)
2. Run the scripts in order (generate → cluster → visualize)
3. Look at `results/elbow_curve.png` to understand K selection
4. Review `results/cluster_profiles.csv` to see segment characteristics

### For Advanced Study
1. Modify `generate_data.py` to create different user patterns
2. Experiment with different K values in `clustering.py`
3. Try removing feature scaling and observe the impact
4. Add outliers and see how clusters change
5. Compare KMeans with DBSCAN or Hierarchical clustering

---

## 🔬 Key Concepts to Understand

### 1. Feature Scaling
KMeans uses Euclidean distance, so features must be on the same scale.
- **Try**: Comment out scaling in `clustering.py` and see what happens

### 2. Choosing K
The elbow method helps find optimal K, but it's not always obvious.
- **Try**: Use K=3, K=5, and K=8 and compare results

### 3. Cluster Interpretation
Mathematical clusters need business labels.
- **Try**: Look at `cluster_profiles.csv` and name each cluster

### 4. KMeans Limitations
- Assumes spherical clusters
- Sensitive to outliers
- Requires pre-specifying K
- **Try**: Add extreme users (1000 sessions/week) and re-cluster

---

## 💡 Tips

- Start with K=5 (matches our 5 true segments)
- Check silhouette score: >0.5 is good, >0.7 is excellent
- If clusters look weird, check if scaling is applied
- Real-world: validate clusters with A/B tests or domain experts

---

## 📞 Common Issues

**"Data file not found"**
→ Run `python generate_data.py` first

**"Module not found"**
→ Run `pip install -r requirements.txt`

**Clusters don't match true segments**
→ This is expected! KMeans finds mathematical patterns, not ground truth

**Poor silhouette score (<0.3)**
→ Try different K values or check for outliers
