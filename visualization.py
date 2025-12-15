import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np



# initialize visual style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def generate_cluster_profile(rfm_df):
    """Generate summarized cluster profile from RFM data"""
    cluster_profile = rfm_df.groupby('Cluster_Name').agg({
        'Recency': ['mean', 'std'],
        'Frequency': ['mean','std'],
        'Monetary': ['mean', 'std'],
        'CustomerID': 'count',
        'CustAccountBalance': 'mean'
    }).round(2)


    cluster_profile.columns = ['_'.join(col).strip() for col in cluster_profile.columns.values]
    cluster_profile = cluster_profile.rename(columns={
        'Recency_mean' : 'Avg_Recency', 'Recency_std': 'Std_Recency',
        'Frequency_mean': 'Avg_Frequency', 'Frequency_std': 'Std_Frequency',
        'Monetary_mean': 'Avg_Monetary', 'Monetary_std': 'Std_Monetary',
        'CustomerID_count': 'Customer_Count', 'CustAccountBalance_mean': 'Avg_Account_Balance'
    })

    cluster_profile['percentage'] = (cluster_profile['Customer_Count']/len(rfm_df)*100).round(2)

    return cluster_profile






def plot_segmentation_distribution(rfm_df):
    """Generate pie chart of customer segmentationdistribution"""
    segment_count = rfm_df['Cluster_Name'].value_counts()
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
    explode = [0.05] * len(segment_count)

    fig, ax = plt.subplots(figsize=(12,8))
    wedges, texts, autotexts = ax.pie(
        segment_count.values,
        labels=segment_count.index,
        autopct=lambda p: f'{p:.1f}%\n({int(p*sum(segment_count.values)/100):,})',
        startangle = 90,
        colors = colors[:len(segment_count)],
        explode = explode,
        shadow=True
        )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')

    plt.title("RFM Customer Segmentation Distribution\n", fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    return fig


def plot_rfm_comparison(cluster_profile):
    """Generate bar chart comparing RFM metrics across segments"""
    rfm_metrics = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary']
    x_pos = np.arange(len(cluster_profile))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12,6))
    for i, metric in enumerate(rfm_metrics):
        values = cluster_profile[metric].values
        if metric == 'Avg_Monetary':
            values = values / 1000
        ax.bar(x_pos + 1 * width, values, width, label=metric.replace('Avg_', ''), alpha=0.8)

    ax.set_xlabel('Customer Segments')
    ax.set_ylabel('Values (Monetary in Thousand)')
    ax.set_title('Average RFM Values by Segment')
    ax.set_xticks(x_pos + width)
    ax.set_xticklabels(cluster_profile.index, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


def plot_segment_size(cluster_profile):
    """Generate horizontal bar chart comparing segment sizes"""
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']
    segment_sizes = cluster_profile.sort_values('Customer_Count')['Customer_Count']
    fig, ax = plt.subplots(figsize=(10,6))
    bars = ax.barh(range(len(segment_sizes)), segment_sizes.values, color=colors[:len(segment_sizes)])
    ax.set_yticks(range(len(segment_sizes)))
    ax.set_yticklabels(segment_sizes.index)
    ax.set_xlabel("Number of Customers")
    ax.set_title("Segment Size Comaprision")

    for i, v in enumerate(segment_sizes.values):
        ax.text(v + 100, i, f'{v:,}', va='center', fontweight='bold')
        plt.tight_layout()
        return fig
    



def plot_segment_revenue_percentage(rfm_df):
    """Generate a donut chart showing revenue contribution (%) of each segment with percentage labels"""
    revenue_per_segment = rfm_df.groupby('Cluster_Name')['Monetary'].sum()
    total_revenue = revenue_per_segment.sum()
    revenue_pct = (revenue_per_segment / total_revenue *100).round(2).sort_values(ascending=False)

    #define color
    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD', '#98D8C8']

    #create donut chart
    fig, ax = plt.subplots(figsize=(8, 8))
    wedges, texts = ax.pie(
        revenue_pct.values,
        labels=[f"{v}%" for v in revenue_pct.values],
        colors=colors[:len(revenue_pct)],
        startangle=90,
        wedgeprops=dict(width=0.4)
    )

    #Optional: make labels larger and bold
    for text in texts:
        text.set_fontsize(9)
        text.set_fontweight('bold')
        text.set_rotation(90)


    # Add legend for full segment name
    ax.legend(
        wedges,
        revenue_pct.index,
        title="Customer Segments",
        loc='center left',
        bbox_to_anchor=(1, 0, 0.5, 1)
    )

    ax.set_title("Revenue Contribution by Customer Segment", fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig





    