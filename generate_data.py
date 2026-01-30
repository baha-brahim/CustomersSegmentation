"""
Generate synthetic user behavior data for app user segmentation.

This script creates realistic user data with different behavior patterns
representing new users, regular users, power users, at-risk users, etc.
"""

import numpy as np
import pandas as pd
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

def generate_user_segment(n_users, segment_name, params):
    """
    Generate users for a specific segment with characteristic behavior patterns.
    
    Args:
        n_users: Number of users to generate
        segment_name: Name of the segment
        params: Dictionary with mean and std for each feature
    
    Returns:
        DataFrame with user data
    """
    data = {
        'user_id': [f'user_{segment_name}_{i:04d}' for i in range(n_users)],
        'sessions_per_week': np.maximum(0, np.random.normal(
            params['sessions_mean'], params['sessions_std'], n_users
        )),
        'avg_session_length_min': np.maximum(0, np.random.normal(
            params['session_length_mean'], params['session_length_std'], n_users
        )),
        'total_actions': np.maximum(0, np.random.normal(
            params['actions_mean'], params['actions_std'], n_users
        )).astype(int),
        'days_since_last_activity': np.maximum(0, np.random.normal(
            params['days_since_mean'], params['days_since_std'], n_users
        )),
        'true_segment': segment_name
    }
    
    return pd.DataFrame(data)

def main():
    """Generate complete dataset with multiple user segments."""
    
    print("🔄 Generating synthetic user data...")
    
    # Define behavior patterns for each user segment
    segments = {
        'new_users': {
            'count': 200,
            'params': {
                'sessions_mean': 2.0,      # Few sessions
                'sessions_std': 1.0,
                'session_length_mean': 3.0, # Short sessions
                'session_length_std': 1.5,
                'actions_mean': 15,         # Few actions
                'actions_std': 8,
                'days_since_mean': 2.0,     # Very recent
                'days_since_std': 1.5
            }
        },
        'regular_users': {
            'count': 350,
            'params': {
                'sessions_mean': 5.0,       # Moderate activity
                'sessions_std': 2.0,
                'session_length_mean': 8.0,  # Medium sessions
                'session_length_std': 3.0,
                'actions_mean': 50,          # Moderate actions
                'actions_std': 20,
                'days_since_mean': 1.5,      # Recent
                'days_since_std': 1.0
            }
        },
        'power_users': {
            'count': 150,
            'params': {
                'sessions_mean': 12.0,       # High activity
                'sessions_std': 3.0,
                'session_length_mean': 20.0, # Long sessions
                'session_length_std': 5.0,
                'actions_mean': 150,         # Many actions
                'actions_std': 40,
                'days_since_mean': 0.5,      # Very recent
                'days_since_std': 0.5
            }
        },
        'at_risk_users': {
            'count': 180,
            'params': {
                'sessions_mean': 1.0,        # Low recent activity
                'sessions_std': 0.8,
                'session_length_mean': 2.0,  # Brief sessions
                'session_length_std': 1.0,
                'actions_mean': 8,           # Few actions
                'actions_std': 5,
                'days_since_mean': 15.0,     # Haven't returned
                'days_since_std': 8.0
            }
        },
        'casual_users': {
            'count': 120,
            'params': {
                'sessions_mean': 1.5,        # Sporadic
                'sessions_std': 0.8,
                'session_length_mean': 5.0,  # Medium sessions
                'session_length_std': 2.0,
                'actions_mean': 25,          # Some actions
                'actions_std': 12,
                'days_since_mean': 7.0,      # Week ago
                'days_since_std': 4.0
            }
        }
    }
    
    # Generate data for each segment
    all_segments = []
    for segment_name, config in segments.items():
        segment_data = generate_user_segment(
            config['count'], 
            segment_name, 
            config['params']
        )
        all_segments.append(segment_data)
        print(f"  ✓ Generated {config['count']} {segment_name}")
    
    # Combine all segments
    df = pd.concat(all_segments, ignore_index=True)
    
    # Shuffle the data
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Round numeric values for cleaner data
    df['sessions_per_week'] = df['sessions_per_week'].round(1)
    df['avg_session_length_min'] = df['avg_session_length_min'].round(1)
    df['days_since_last_activity'] = df['days_since_last_activity'].round(1)
    
    # Create data directory if it doesn't exist
    data_dir = Path('data')
    data_dir.mkdir(exist_ok=True)
    
    # Save to CSV
    output_path = data_dir / 'user_data.csv'
    df.to_csv(output_path, index=False)
    
    print(f"\n✅ Generated {len(df)} total users")
    print(f"📁 Saved to: {output_path}")
    print(f"\n📊 Dataset preview:")
    print(df.head(10))
    print(f"\n📈 Summary statistics:")
    print(df.describe())
    print(f"\n🏷️  True segment distribution:")
    print(df['true_segment'].value_counts())

if __name__ == '__main__':
    main()
