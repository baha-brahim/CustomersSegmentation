"""
Visualize KMeans clustering results.

Creates multiple plots to help interpret and validate the clustering:
1. 2D scatter plots of clusters (using PCA for dimensionality reduction)
2. Feature distributions by cluster
3. Cluster size comparison
4. Radar chart of cluster characteristics
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from pathlib import Path

# Set style for better-looking plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

def load_results():
    """Load clustering results."""
    results_path = Path('results') / 'user_clusters.csv'
    profiles_path = Path('results') / 'cluster_profiles.csv'
    
    if not results_path.exists():
        raise FileNotFoundError(
            f"Results not found at {results_path}. "
            "Please run clustering.py first."
        )
    
    df = pd.read_csv(results_path)
    profiles = pd.read_csv(profiles_path)
    
    print(f"📊 Loaded results for {len(df)} users in {df['cluster'].nunique()} clusters")
    return df, profiles

def plot_clusters_2d(df):
    """
    Visualize clusters in 2D using PCA.
    
    Since we have 4 features, we use PCA to project down to 2D for visualization.
    This shows cluster separation but loses some information.
    """
    print("\n🎨 Creating 2D cluster visualization (using PCA)...")
    
    # Prepare features
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    X = df[feature_cols].values
    
    # Scale and reduce to 2D
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_scaled)
    
    # Create plot
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot each cluster with different color
    clusters = sorted(df['cluster'].unique())
    colors = plt.cm.Set2(np.linspace(0, 1, len(clusters)))
    
    for idx, cluster_id in enumerate(clusters):
        mask = df['cluster'] == cluster_id
        ax.scatter(
            X_2d[mask, 0],
            X_2d[mask, 1],
            c=[colors[idx]],
            label=f'Cluster {cluster_id}',
            alpha=0.6,
            s=50,
            edgecolors='black',
            linewidth=0.5
        )
    
    ax.set_xlabel(f'First Principal Component ({pca.explained_variance_ratio_[0]:.1%} variance)', 
                  fontsize=12)
    ax.set_ylabel(f'Second Principal Component ({pca.explained_variance_ratio_[1]:.1%} variance)', 
                  fontsize=12)
    ax.set_title('User Clusters Visualized in 2D (PCA Projection)', 
                 fontsize=14, fontweight='bold')
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_path = Path('results') / 'clusters_2d.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {output_path}")
    
    # Print variance explained
    total_variance = pca.explained_variance_ratio_.sum()
    print(f"  ℹ️  2D plot shows {total_variance:.1%} of total variance")

def plot_feature_distributions(df):
    """Create box plots showing feature distributions for each cluster."""
    print("\n📊 Creating feature distribution plots...")
    
    feature_cols = [
        'sessions_per_week',
        'avg_session_length_min',
        'total_actions',
        'days_since_last_activity'
    ]
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, col in enumerate(feature_cols):
        ax = axes[idx]
        
        # Create box plot
        df.boxplot(column=col, by='cluster', ax=ax)
        
        # Improve formatting
        ax.set_title(col.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_xlabel('Cluster', fontsize=11)
        ax.set_ylabel('Value', fontsize=11)
        
    plt.suptitle('Feature Distributions by Cluster', 
                 fontsize=14, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    output_path = Path('results') / 'feature_distributions.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {output_path}")

def plot_cluster_profiles(profiles):
    """Create a radar chart showing cluster characteristics."""
    print("\n🕸️  Creating cluster profile radar chart...")
    
    # Select features for radar chart
    feature_cols = [
        'avg_sessions_per_week',
        'avg_avg_session_length_min',
        'avg_total_actions',
        'avg_days_since_last_activity'
    ]
    
    # Normalize features to 0-1 scale for radar chart
    from sklearn.preprocessing import MinMaxScaler
    scaler = MinMaxScaler()
    
    feature_data = profiles[feature_cols].values
    normalized_data = scaler.fit_transform(feature_data)
    
    # Create radar chart
    num_vars = len(feature_cols)
    angles = np.linspace(0, 2 * np.pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(profiles)))
    
    for idx, (_, row) in enumerate(profiles.iterrows()):
        values = normalized_data[idx].tolist()
        values += values[:1]  # Complete the circle
        
        ax.plot(angles, values, 'o-', linewidth=2, 
                label=f"Cluster {row['cluster_id']}", color=colors[idx])
        ax.fill(angles, values, alpha=0.15, color=colors[idx])
    
    # Set labels
    labels = [col.replace('avg_', '').replace('_', ' ').title() 
              for col in feature_cols]
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.set_title('Cluster Profiles (Normalized Features)', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    ax.grid(True)
    
    plt.tight_layout()
    output_path = Path('results') / 'cluster_profiles_radar.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {output_path}")

def plot_cluster_sizes(profiles):
    """Create a bar chart showing cluster sizes."""
    print("\n📊 Creating cluster size comparison...")
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = plt.cm.Set2(np.linspace(0, 1, len(profiles)))
    
    bars = ax.bar(
        profiles['cluster_id'].astype(str),
        profiles['size'],
        color=colors,
        edgecolor='black',
        linewidth=1.5
    )
    
    # Add percentage labels on bars
    for idx, (bar, pct) in enumerate(zip(bars, profiles['pct_of_total'])):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2.,
            height,
            f'{int(height)}\n({pct:.1f}%)',
            ha='center',
            va='bottom',
            fontsize=11,
            fontweight='bold'
        )
    
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Number of Users', fontsize=12)
    ax.set_title('Cluster Sizes', fontsize=14, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    output_path = Path('results') / 'cluster_sizes.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {output_path}")

def create_heatmap(profiles):
    """Create a heatmap of cluster characteristics."""
    print("\n🔥 Creating cluster characteristics heatmap...")
    
    feature_cols = [
        'avg_sessions_per_week',
        'avg_avg_session_length_min',
        'avg_total_actions',
        'avg_days_since_last_activity'
    ]
    
    # Prepare data for heatmap
    heatmap_data = profiles[['cluster_id'] + feature_cols].set_index('cluster_id')
    
    # Normalize for better color scaling
    from sklearn.preprocessing import StandardScaler
    scaler = StandardScaler()
    normalized_data = scaler.fit_transform(heatmap_data)
    normalized_df = pd.DataFrame(
        normalized_data,
        index=heatmap_data.index,
        columns=[col.replace('avg_', '').replace('_', ' ').title() 
                for col in heatmap_data.columns]
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    sns.heatmap(
        normalized_df.T,
        annot=True,
        fmt='.2f',
        cmap='RdYlGn',
        center=0,
        cbar_kws={'label': 'Standardized Value'},
        linewidths=1,
        linecolor='black',
        ax=ax
    )
    
    ax.set_title('Cluster Characteristics Heatmap (Standardized)', 
                 fontsize=14, fontweight='bold')
    ax.set_xlabel('Cluster', fontsize=12)
    ax.set_ylabel('Feature', fontsize=12)
    
    plt.tight_layout()
    output_path = Path('results') / 'cluster_heatmap.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"  ✓ Saved to {output_path}")

def main():
    """Create all visualizations."""
    print("=" * 80)
    print("🎨 Visualizing Clustering Results")
    print("=" * 80)
    
    # Load results
    df, profiles = load_results()
    
    # Create visualizations
    plot_clusters_2d(df)
    plot_feature_distributions(df)
    plot_cluster_profiles(profiles)
    plot_cluster_sizes(profiles)
    create_heatmap(profiles)
    
    print("\n" + "=" * 80)
    print("✅ All visualizations created!")
    print(f"📁 Check the 'results' folder for:")
    print("   - clusters_2d.png: 2D scatter plot of clusters")
    print("   - feature_distributions.png: Box plots by cluster")
    print("   - cluster_profiles_radar.png: Radar chart of cluster characteristics")
    print("   - cluster_sizes.png: Bar chart of cluster sizes")
    print("   - cluster_heatmap.png: Heatmap of cluster features")
    print("=" * 80)

if __name__ == '__main__':
    main()
