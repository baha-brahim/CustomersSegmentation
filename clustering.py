"""
KMeans Clustering for User Segmentation

This script demonstrates:
1. Feature preprocessing and scaling
2. Elbow method to find optimal K
3. KMeans clustering
4. Cluster interpretation and profiling
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from pathlib import Path

def load_data():
    """Load user data from CSV."""
    data_path = Path('data') / 'user_data.csv'
    if not data_path.exists():
        raise FileNotFoundError(
            f"Data file not found at {data_path}. "
            "Please run generate_data.py first."
        )
    df = pd.read_csv(data_path)
    print(f"📊 Loaded {len(df)} users")
    return df

def prepare_features(df):
    """
    Extract and scale features for clustering.
    
    KMeans is sensitive to feature scales, so we standardize all features
    to have mean=0 and std=1.
    """
    # Select features for clustering
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    
    X = df[feature_cols].values
    
    # Standardize features (critical for KMeans!)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    print(f"✓ Scaled {len(feature_cols)} features")
    print(f"  Features: {', '.join(feature_cols)}")
    
    return X_scaled, scaler, feature_cols

def find_optimal_k(X, k_range=range(2, 11)):
    """
    Use elbow method and silhouette score to find optimal K.
    
    The elbow method plots inertia (within-cluster sum of squares) vs K.
    The optimal K is often at the "elbow" where adding more clusters
    doesn't significantly reduce inertia.
    """
    print("\n🔍 Finding optimal number of clusters...")
    
    inertias = []
    silhouette_scores = []
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X)
        
        inertias.append(kmeans.inertia_)
        silhouette_scores.append(silhouette_score(X, kmeans.labels_))
        
        print(f"  K={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.3f}")
    
    # Plot elbow curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Inertia plot
    ax1.plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
    ax1.set_xlabel('Number of Clusters (K)', fontsize=12)
    ax1.set_ylabel('Inertia (Within-Cluster Sum of Squares)', fontsize=12)
    ax1.set_title('Elbow Method: Finding Optimal K', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(k_range)
    
    # Silhouette plot
    ax2.plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
    ax2.set_xlabel('Number of Clusters (K)', fontsize=12)
    ax2.set_ylabel('Silhouette Score', fontsize=12)
    ax2.set_title('Silhouette Score vs K', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(k_range)
    
    plt.tight_layout()
    
    # Save plot
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    plt.savefig(results_dir / 'elbow_curve.png', dpi=300, bbox_inches='tight')
    print(f"\n📈 Saved elbow curve to results/elbow_curve.png")
    
    # Suggest optimal K (this is subjective, could also use silhouette)
    # For demonstration, we'll use K=5 to match our generated segments
    optimal_k = 5
    print(f"\n💡 Suggested K={optimal_k} (look for the elbow in the inertia plot)")
    
    return optimal_k, inertias, silhouette_scores

def fit_kmeans(X, k):
    """Fit KMeans model with specified K."""
    print(f"\n🤖 Fitting KMeans with K={k}...")
    
    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10,      # Run 10 times with different initializations
        max_iter=300    # Max iterations per run
    )
    
    labels = kmeans.fit_predict(X)
    
    print(f"✓ Clustering complete")
    print(f"  Final inertia: {kmeans.inertia_:.2f}")
    print(f"  Silhouette score: {silhouette_score(X, labels):.3f}")
    
    return kmeans, labels

def profile_clusters(df, labels, feature_cols):
    """
    Analyze and interpret each cluster.
    
    This is where we give business meaning to the mathematical clusters.
    """
    print("\n📋 Cluster Profiles:")
    print("=" * 80)
    
    df_with_clusters = df.copy()
    df_with_clusters['cluster'] = labels
    
    # Analyze each cluster
    cluster_profiles = []
    
    for cluster_id in sorted(df_with_clusters['cluster'].unique()):
        cluster_data = df_with_clusters[df_with_clusters['cluster'] == cluster_id]
        
        profile = {
            'cluster_id': cluster_id,
            'size': len(cluster_data),
            'pct_of_total': len(cluster_data) / len(df) * 100
        }
        
        # Calculate mean values for each feature
        for col in feature_cols:
            profile[f'avg_{col}'] = cluster_data[col].mean()
        
        cluster_profiles.append(profile)
        
        # Print profile
        print(f"\n🏷️  Cluster {cluster_id} ({len(cluster_data)} users, {profile['pct_of_total']:.1f}%)")
        print(f"   Sessions/week: {profile['avg_sessions_per_week']:.1f}")
        print(f"   Avg session length: {profile['avg_avg_session_length_min']:.1f} min")
        print(f"   Total actions: {profile['avg_total_actions']:.0f}")
        print(f"   Days since last activity: {profile['avg_days_since_last_activity']:.1f}")
        
        # Suggest cluster name based on characteristics
        avg_sessions = profile['avg_sessions_per_week']
        avg_days_since = profile['avg_days_since_last_activity']
        avg_actions = profile['avg_total_actions']
        
        if avg_days_since > 10:
            suggestion = "AT-RISK USERS (haven't returned recently)"
        elif avg_sessions > 10 and avg_actions > 100:
            suggestion = "POWER USERS (highly engaged)"
        elif avg_sessions < 2 and avg_days_since < 5:
            suggestion = "NEW USERS (recently joined, low activity)"
        elif avg_sessions >= 4 and avg_sessions <= 8:
            suggestion = "REGULAR USERS (consistent moderate usage)"
        else:
            suggestion = "CASUAL USERS (sporadic engagement)"
        
        print(f"   💡 Suggested label: {suggestion}")
    
    print("\n" + "=" * 80)
    
    return pd.DataFrame(cluster_profiles)

def save_results(df, labels, cluster_profiles):
    """Save clustering results to CSV."""
    # Add cluster labels to original data
    df_with_clusters = df.copy()
    df_with_clusters['cluster'] = labels
    
    # Save user-level results
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    
    user_results_path = results_dir / 'user_clusters.csv'
    df_with_clusters.to_csv(user_results_path, index=False)
    print(f"\n💾 Saved user clusters to {user_results_path}")
    
    # Save cluster profiles
    profiles_path = results_dir / 'cluster_profiles.csv'
    cluster_profiles.to_csv(profiles_path, index=False)
    print(f"💾 Saved cluster profiles to {profiles_path}")
    
    return df_with_clusters

def main():
    """Main clustering pipeline."""
    print("=" * 80)
    print("🎯 KMeans User Segmentation")
    print("=" * 80)
    
    # 1. Load data
    df = load_data()
    
    # 2. Prepare features (scaling is critical!)
    X_scaled, scaler, feature_cols = prepare_features(df)
    
    # 3. Find optimal K
    optimal_k, inertias, silhouette_scores = find_optimal_k(X_scaled)
    
    # 4. Fit KMeans with optimal K
    kmeans, labels = fit_kmeans(X_scaled, optimal_k)
    
    # 5. Profile and interpret clusters
    cluster_profiles = profile_clusters(df, labels, feature_cols)
    
    # 6. Save results
    df_with_clusters = save_results(df, labels, cluster_profiles)
    
    print("\n" + "=" * 80)
    print("✅ Clustering complete! Next steps:")
    print("   1. Review results/elbow_curve.png to validate K choice")
    print("   2. Check results/cluster_profiles.csv for segment insights")
    print("   3. Run visualize.py to create cluster visualizations")
    print("=" * 80)
    
    # Compare with true labels (if available)
    if 'true_segment' in df.columns:
        print("\n🔬 Validation: Comparing KMeans clusters with true segments")
        comparison = pd.crosstab(
            df_with_clusters['cluster'], 
            df_with_clusters['true_segment'],
            margins=True
        )
        print(comparison)

if __name__ == '__main__':
    main()
