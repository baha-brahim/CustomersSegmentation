# 📦 Project Files Overview

## Core Scripts

### 1. generate_data.py
**Purpose**: Creates synthetic user behavior data

**What it does**:
- Generates ~1000 users across 5 distinct segments
- Each user has 4 behavioral features
- Adds realistic noise to data
- Saves to `data/user_data.csv`

**Run**: `python generate_data.py`

**Output**: CSV with columns:
- user_id
- sessions_per_week
- avg_session_length_min
- total_actions
- days_since_last_activity
- true_segment (for validation)

---

### 2. clustering.py
**Purpose**: Main KMeans clustering implementation

**What it does**:
1. Loads and scales data (StandardScaler)
2. Runs elbow method to find optimal K
3. Fits KMeans with chosen K
4. Profiles each cluster
5. Saves results and cluster assignments

**Run**: `python clustering.py`

**Output**:
- `results/elbow_curve.png` - Visualization for K selection
- `results/user_clusters.csv` - Users with cluster labels
- `results/cluster_profiles.csv` - Cluster statistics

**Key Features**:
- Feature scaling (critical!)
- Silhouette score calculation
- Automatic cluster profiling
- Suggested cluster names

---

### 3. visualize.py
**Purpose**: Create visualizations of clustering results

**What it does**:
1. 2D scatter plot using PCA
2. Feature distribution box plots
3. Radar chart of cluster characteristics
4. Cluster size comparison
5. Heatmap of features by cluster

**Run**: `python visualize.py`

**Output**: 5 PNG files in `results/` folder

**Visualizations**:
- `clusters_2d.png` - PCA projection of clusters
- `feature_distributions.png` - Box plots by cluster
- `cluster_profiles_radar.png` - Radar chart
- `cluster_sizes.png` - Bar chart of sizes
- `cluster_heatmap.png` - Feature heatmap

---

### 4. pitfalls_demo.py
**Purpose**: Educational script showing common KMeans mistakes

**What it demonstrates**:
1. Impact of forgetting feature scaling
2. Choosing wrong K value
3. Sensitivity to outliers
4. Random initialization effects

**Run**: `python pitfalls_demo.py`

**Output**: Console output comparing different scenarios

**Learning value**: High - shows what NOT to do!

---

## Documentation

### README.md
- Project overview
- Business context
- KMeans advantages and limitations
- Getting started guide
- Learning objectives
- Experiment ideas

### QUICKSTART.md
- Step-by-step instructions
- File descriptions
- Learning path
- Common issues and solutions

### PROJECT_FILES.md (this file)
- Detailed breakdown of each script
- File structure
- Usage examples

---

## Configuration Files

### requirements.txt
Python dependencies:
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn

Install with: `pip install -r requirements.txt`

### .gitignore
Excludes common Python artifacts and IDE files

---

## Directory Structure

```
kmeans-user-segmentation/
│
├── README.md                    # Main documentation
├── QUICKSTART.md                # Quick start guide
├── PROJECT_FILES.md             # This file
├── requirements.txt             # Dependencies
├── .gitignore                   # Git ignore rules
│
├── generate_data.py             # Data generation script
├── clustering.py                # Main clustering script
├── visualize.py                 # Visualization script
├── pitfalls_demo.py             # Educational pitfalls demo
│
├── data/                        # Generated datasets
│   └── user_data.csv           # Raw user data (generated)
│
└── results/                     # Output files
    ├── user_clusters.csv       # Users with cluster labels
    ├── cluster_profiles.csv    # Cluster statistics
    ├── elbow_curve.png         # K selection plot
    ├── clusters_2d.png         # 2D scatter plot
    ├── feature_distributions.png
    ├── cluster_profiles_radar.png
    ├── cluster_sizes.png
    └── cluster_heatmap.png
```

---

## Workflow

### Standard Workflow
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate data
python generate_data.py

# 3. Run clustering
python clustering.py

# 4. Create visualizations
python visualize.py

# 5. (Optional) Learn about pitfalls
python pitfalls_demo.py
```

### Experimentation Workflow
```bash
# Try different K values
# Edit clustering.py, change optimal_k value

# Try without scaling
# Comment out scaling in clustering.py

# Add outliers
# Edit generate_data.py to add extreme values

# Compare algorithms
# Modify clustering.py to try DBSCAN or Hierarchical
```

---

## Key Learning Points

### Feature Engineering
- 4 behavioral metrics create meaningful segments
- Feature scaling is CRITICAL for KMeans
- Different features capture different aspects of engagement

### K Selection
- Elbow method: look for the "bend" in inertia plot
- Silhouette score: higher is better (range: -1 to 1)
- Business context matters: K=3 vs K=10 depends on use case

### Cluster Interpretation
- Mathematical clusters need business labels
- Profile clusters by averaging features
- Compare to domain knowledge for validation

### KMeans Limitations
- Assumes spherical clusters of similar size
- Sensitive to outliers
- Requires choosing K beforehand
- Scale-dependent

---

## Extension Ideas

1. **Add more features**: Purchase amount, referral count, etc.
2. **Time series**: Track how users move between clusters over time
3. **Compare algorithms**: KMeans vs DBSCAN vs Hierarchical
4. **Real data**: Apply to actual app analytics
5. **A/B testing**: Test personalized experiences per cluster
6. **Cluster stability**: Re-run on different samples, check consistency

---

## Common Questions

**Q: Why do KMeans clusters not match true segments?**
A: KMeans finds mathematical patterns, not ground truth. It minimizes within-cluster variance, which may not align with your predefined labels.

**Q: What's a good silhouette score?**
A: >0.5 is good, >0.7 is excellent. <0.3 suggests poor clustering.

**Q: How do I choose K?**
A: Use elbow method, silhouette score, and business requirements. There's no "perfect" K.

**Q: Can I use KMeans with categorical features?**
A: Not directly. Use one-hot encoding or try K-Modes instead.

**Q: Why is scaling important?**
A: KMeans uses Euclidean distance. Features with larger ranges dominate without scaling.

---

## Troubleshooting

**Error: "Data file not found"**
→ Run `generate_data.py` first

**Error: "No module named 'sklearn'"**
→ Run `pip install -r requirements.txt`

**Poor clustering results**
→ Check if features are scaled
→ Try different K values
→ Check for outliers

**Visualizations look weird**
→ Ensure `clustering.py` ran successfully
→ Check that results/ folder has CSV files

---

**Happy Clustering! 🎯**
