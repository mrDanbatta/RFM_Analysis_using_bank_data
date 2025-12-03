import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns


# Inisialize visualization style
plt.style.use('seaborn-v0_8')
sns.set_palette('husl')

def generate_cluster_profiles(rfm_df):
    """Generate summarized cluster profiles from RFM data."""
    cluster_profiles = rfm_df.groupby('Cluster_Name').agg({
        'Recency': ['mean', 'std'],
        'Frequency': ['mean', 'std'],
        'Monetary': ['mean', 'std'],
        'CustomerID': 'count',
        'CustAccountBalance': 'mean'
    }).round(2)

    cluster_profiles.columns = ['_'.join(col).strip() for col in cluster_profiles.columns.values]
    cluster_profiles = cluster_profiles.rename(columns={
        'Recency_mean': 'Avg_Recency',
        'Recency_std': 'Std_Recency',
        'Frequency_mean': 'Avg_Frequency',
        'Frequency_std': 'Std_Frequency',
        'Monetary_mean': 'Avg_Monetary',
        'Monetary_std': 'Std_Monetary',
        'CustomerID_count': 'Customer_Count',
        'CustAccountBalance_mean': 'Avg_Account_Balance'
    })

    cluster_profiles['Percentage'] = (cluster_profiles['Customer_Count'] / len(rfm_df) * 100).round(2)
    return cluster_profiles


def plot_segmentation_distribution(rfm_df):
    """Generate Piechart for customer segmentation distribution."""
    segment_counts = rfm_df['Cluster_Name'].value_counts()
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0','#ffb3e6','#c4e17f']
    explode = [0.05] * len(segment_counts)

    fig, ax = plt.subplots(figsize=(12, 8))
    wedges, texts, autotexts = ax.pie(
        segment_counts.values,
        labels = segment_counts.index,
        autopct=lambda p: f'{p:.1f}%\n({int(p * sum(segment_counts.values) / 100):,})',
        startangle=90,
        colors=colors[:len(segment_counts)],
        explode=explode,
        shadow=True
    )

    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    plt.title('Customer Segmentation Distribution\n', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    return fig

def plot_rfm_comparison(cluster_profiles):
    """Generate Bar charts comparing RFM metrics across clusters."""
    rfm_metrics = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary']
    x_pos = np.arange(len(cluster_profiles))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 8))
    for i, metric in enumerate(rfm_metrics):
        values = cluster_profiles[metric].values
        if metric == 'Avg_Recency':
            values = values / 1000 #Convert to thousands for better visualization
        ax.bar(x_pos + i * width, values, width, label=metric.replace('Avg_', ''), alpha=0.8)

    ax.set_xlabel('Customer Segments')
    ax.set_ylabel('Values')
    ax.set_title('RFM Metrics Comparison Across Customer Segments')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(cluster_profiles.index, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig

def plot_segment_sizes(cluster_profiles):
    """Generate horizontal bar chart for segment sizes."""
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0','#ffb3e6','#c4e17f']
    segment_sizes = cluster_profiles.sort_values('Customer_Count')['Customer_Count']

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(range(len(segment_sizes)), segment_sizes.values, color=colors[:len(segment_sizes)])
    ax.set_yticks(range(len(segment_sizes)))
    ax.set_yticklabels(segment_sizes.index)
    ax.set_xlabel('Number of Customers')
    ax.set_title('Customer Segment Sizes')

    for i, v in enumerate(segment_sizes.values):
        ax.text(v + 100, i, f'{v:,}', va='center', fontweight='bold')

    plt.tight_layout()
    return fig

def plot_segment_revenue_percentage(rfm_df):
    """Generate a donut chart showing revenue contribution by segment with percentage labels."""

    # Calculate total revenue per segment
    revenue_per_segment = rfm_df.groupby('Cluster_Name')['Monetary'].sum()
    total_revenue = revenue_per_segment.sum()
    revenue_pct = (revenue_per_segment / total_revenue * 100).round(2).sort_values(ascending=False)

    #define colors
    colors = ['#ff9999','#66b3ff','#99ff99','#ffcc99','#c2c2f0','#ffb3e6','#c4e17f']

    # Create donut chart
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, text = ax.pie(
        revenue_pct.values,
        labels= [f"{v}%" for v in revenue_pct.index], # Show % on slices
        colors=colors[:len(revenue_pct)],
        startangle=90,
        wedgeprops=dict(width=0.4)
    )

    # Optional: Make the fonts larger and bold
    for txt in text:
        txt.set_fontsize(6)
        txt.set_fontweight('bold')
        txt.set_rotation(90)

    # Add legend
    ax.legend(
        wedges,
        revenue_pct.index,
        title="Customer Segments",
        loc="center left",
        bbox_to_anchor=(1, 0, 0.5, 1)
    )

    ax.set_title('Revenue Contribution by Customer Segment', fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

