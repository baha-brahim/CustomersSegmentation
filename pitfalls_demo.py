"""
Example script demonstrating common KMeans pitfalls and how to avoid them.

This script shows:
1. What happens without feature scaling
2. Impact of choosing wrong K
3. Sensitivity to outliers
4. Random initialization effects
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from pathlib import Path

def load_data():
    """Load the generated user data."""
    data_path = Path('data') / 'user_data.csv'
    if not data_path.exists():
        raise FileNotFoundError("Please run generate_data.py first")
    return pd.read_csv(data_path)

def demo_without_scaling():
    """
    PITFALL #1: Forgetting to scale features
    
    KMeans uses Euclidean distance, so features with larger ranges
    dominate the clustering. This is a common mistake!
    """
    print("\n" + "=" * 80)
    print("⚠️  PITFALL #1: What happens WITHOUT feature scaling?")
    print("=" * 80)
    
    df = load_data()
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    X = df[feature_cols].values
    
    # Cluster WITHOUT scaling
    kmeans_unscaled = KMeans(n_clusters=5, random_state=42)
    labels_unscaled = kmeans_unscaled.fit_predict(X)
    
    # Cluster WITH scaling
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    kmeans_scaled = KMeans(n_clusters=5, random_state=42)
    labels_scaled = kmeans_scaled.fit_predict(X_scaled)
    
    # Compare
    print("\nFeature ranges (before scaling):")
    for i, col in enumerate(feature_cols):
        print(f"  {col}: {X[:, i].min():.1f} to {X[:, i].max():.1f}")
    
    print(f"\nWithout scaling - Inertia: {kmeans_unscaled.inertia_:.2f}")
    print(f"With scaling - Inertia: {kmeans_scaled.inertia_:.2f}")
    
    # Show which feature dominates without scaling
    feature_ranges = X.max(axis=0) - X.min(axis=0)
    dominant_feature = feature_cols[np.argmax(feature_ranges)]
    print(f"\n💡 Without scaling, '{dominant_feature}' dominates clustering!")
    print("   This is why scaling is CRITICAL for KMeans.")

def demo_wrong_k():
    """
    PITFALL #2: Choosing the wrong K
    
    Too few clusters: miss important segments
    Too many clusters: over-segment and hard to interpret
    """
    print("\n" + "=" * 80)
    print("⚠️  PITFALL #2: Impact of choosing wrong K")
    print("=" * 80)
    
    df = load_data()
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Try different K values
    k_values = [2, 5, 10]
    
    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=42)
        labels = kmeans.fit_predict(X_scaled)
        
        from sklearn.metrics import silhouette_score
        silhouette = silhouette_score(X_scaled, labels)
        
        print(f"\nK={k}:")
        print(f"  Inertia: {kmeans.inertia_:.2f}")
        print(f"  Silhouette score: {silhouette:.3f}")
        
        # Show cluster sizes
        unique, counts = np.unique(labels, return_counts=True)
        print(f"  Cluster sizes: {dict(zip(unique, counts))}")
    
    print("\n💡 K=2 is too simple, K=10 creates too many small clusters.")
    print("   K=5 provides a good balance for this dataset.")

def demo_outliers():
    """
    PITFALL #3: Sensitivity to outliers
    
    KMeans tries to minimize squared distances, so outliers
    can pull cluster centers away from the main data.
    """
    print("\n" + "=" * 80)
    print("⚠️  PITFALL #3: Sensitivity to outliers")
    print("=" * 80)
    
    df = load_data()
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    X = df[feature_cols].values
    
    # Add some extreme outliers
    outliers = np.array([
        [100, 120, 5000, 0],  # Super user
        [100, 100, 4500, 0],  # Super user
        [0.1, 0.5, 1, 180]    # Completely inactive
    ])
    X_with_outliers = np.vstack([X, outliers])
    
    # Scale and cluster
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_with_outliers_scaled = scaler.fit_transform(X_with_outliers)
    
    kmeans_normal = KMeans(n_clusters=5, random_state=42)
    kmeans_normal.fit(X_scaled)
    
    kmeans_outliers = KMeans(n_clusters=5, random_state=42)
    kmeans_outliers.fit(X_with_outliers_scaled)
    
    print(f"\nWithout outliers - Inertia: {kmeans_normal.inertia_:.2f}")
    print(f"With outliers - Inertia: {kmeans_outliers.inertia_:.2f}")
    print(f"\n💡 Outliers increase inertia by {(kmeans_outliers.inertia_ - kmeans_normal.inertia_):.2f}")
    print("   Consider removing outliers or using DBSCAN instead.")

def demo_initialization():
    """
    PITFALL #4: Random initialization can give different results
    
    KMeans uses random initialization, so different runs can
    produce slightly different clusters.
    """
    print("\n" + "=" * 80)
    print("⚠️  PITFALL #4: Impact of random initialization")
    print("=" * 80)
    
    df = load_data()
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    X = df[feature_cols].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Run with different random seeds
    inertias = []
    for seed in range(5):
        kmeans = KMeans(n_clusters=5, random_state=seed, n_init=1)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    print("\nInertia for different random seeds:")
    for seed, inertia in enumerate(inertias):
        print(f"  Seed {seed}: {inertia:.2f}")
    
    print(f"\n💡 Variation: {max(inertias) - min(inertias):.2f}")
    print("   Use n_init=10 (default) to run multiple times and pick best result.")

def main():
    """Run all pitfall demonstrations."""
    print("=" * 80)
    print("🎓 KMeans Pitfalls and How to Avoid Them")
    print("=" * 80)
    
    try:
        demo_without_scaling()
        demo_wrong_k()
        demo_outliers()
        demo_initialization()
        
        print("\n" + "=" * 80)
        print("✅ Pitfall demos complete!")
        print("\n📚 Key Takeaways:")
        print("   1. ALWAYS scale features before KMeans")
        print("   2. Use elbow method or silhouette score to choose K")
        print("   3. Check for and handle outliers")
        print("   4. Use n_init=10+ for stable results")
        print("   5. Validate clusters with domain knowledge")
        print("=" * 80)
        
    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please run generate_data.py first.")

if __name__ == '__main__':
    main()
