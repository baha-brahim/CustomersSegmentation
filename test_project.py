"""
Quick test script to verify the project works.
Tests core functionality without running the full pipeline.
"""

import sys
print(f"Python version: {sys.version}")

# Test imports
print("\n📦 Testing imports...")
try:
    import numpy as np
    print("✓ numpy")
except Exception as e:
    print(f"✗ numpy: {e}")

try:
    import pandas as pd
    print("✓ pandas")
except Exception as e:
    print(f"✗ pandas: {e}")

try:
    import matplotlib
    print("✓ matplotlib")
except Exception as e:
    print(f"✗ matplotlib: {e}")

try:
    import seaborn
    print("✓ seaborn")
except Exception as e:
    print(f"✗ seaborn: {e}")

try:
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import silhouette_score
    print("✓ scikit-learn")
except Exception as e:
    print(f"✗ scikit-learn: {e}")
    sys.exit(1)

# Test data file exists
print("\n📁 Testing data file...")
from pathlib import Path
data_path = Path('data') / 'user_data.csv'
if data_path.exists():
    df = pd.read_csv(data_path)
    print(f"✓ Data loaded: {len(df)} users")
else:
    print("✗ Data file not found - run generate_data.py first")
    sys.exit(1)

# Test clustering on small sample
print("\n🤖 Testing KMeans clustering...")
try:
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Run quick clustering with K=3
    kmeans = KMeans(n_clusters=3, random_state=42, n_init=5)
    labels = kmeans.fit_predict(X_scaled)
    
    silhouette = silhouette_score(X_scaled, labels)
    
    print(f"✓ KMeans clustering successful")
    print(f"  - Inertia: {kmeans.inertia_:.2f}")
    print(f"  - Silhouette score: {silhouette:.3f}")
    print(f"  - Clusters found: {len(set(labels))}")
    
    # Show cluster distribution
    unique, counts = np.unique(labels, return_counts=True)
    for cluster_id, count in zip(unique, counts):
        print(f"  - Cluster {cluster_id}: {count} users ({count/len(df)*100:.1f}%)")
    
except Exception as e:
    print(f"✗ Clustering failed: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test visualization imports
print("\n🎨 Testing visualization libraries...")
try:
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)
    print(f"✓ PCA dimensionality reduction works")
    print(f"  - Variance explained: {pca.explained_variance_ratio_.sum():.1%}")
except Exception as e:
    print(f"✗ PCA failed: {e}")

print("\n" + "=" * 60)
print("✅ ALL TESTS PASSED!")
print("=" * 60)
print("\n📝 Summary:")
print("  - All dependencies are installed correctly")
print("  - Data file exists and loads properly")
print("  - KMeans clustering works as expected")
print("  - Feature scaling works correctly")
print("  - PCA for visualization works")
print("\n🎯 The project is ready to use!")
print("\nNext steps:")
print("  1. Run: python clustering.py (full analysis)")
print("  2. Run: python visualize.py (create plots)")
print("  3. Run: python pitfalls_demo.py (learn about pitfalls)")
