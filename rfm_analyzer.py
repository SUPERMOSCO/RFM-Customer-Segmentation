import pandas as pd
import numpy as np
import logging
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

def calculate_rfm_scores(rfm_data):
    if rfm_data is None:
        logging.info("No RFM data available for scoring.")
        return None
    
    logging.info("Calculating RFM scores and segmentation...")

    rfm_data['R_Score'] = pd.qcut(rfm_data['Recency'], q=5, labels=[5, 4, 3, 2, 1])
    rfm_data['F_Score'] = pd.qcut(rfm_data['Frequency'], q=5, labels=[1, 2, 3, 4, 5])
    rfm_data['M_Score'] = pd.qcut(rfm_data['Monetary'], q=5, labels=[1, 2, 3, 4, 5])

    # Converting to numeric
    rfm_data['R_Score'] = rfm_data['R_Score'].astype(int)
    rfm_data['F_Score'] = rfm_data['F_Score'].astype(int)
    rfm_data['M_Score'] = rfm_data['M_Score'].astype(int)

    # Create RFM combined score
    rfm_data['RFM_Score'] = rfm_data['R_Score'] + rfm_data['F_Score'] + rfm_data['M_Score']
    rfm_data['RFM_Group'] = rfm_data['R_Score'].astype(str) + rfm_data['F_Score'].astype(str) + rfm_data['M_Score'].astype(str)

    logging.info("RFM scoring and segementation completed successfully.")
    logging.info(f"Average RFM score: {rfm_data['RFM_Score'].mean():.2f}")

    return rfm_data






def prepare_data_for_clustering(rfm_data):
    """Preparing RFM data for clustering."""
    if rfm_data is None:
        logging.info("No RFM data available for cluster preparation.")
        return None
    
    logging.info("Preparation of RFM data for clustering...")

    # Extract key columns
    rfm_clusters = rfm_data[['Recency','Frequency','Monetary']].copy()

    # log transforamtion to reduce skewness
    rfm_clusters['Recency'] = np.log1p(rfm_clusters['Recency'])
    rfm_clusters['Frequency'] = np.log1p(rfm_clusters['Frequency'])
    rfm_clusters['Monetary'] = np.log1p(rfm_clusters['Monetary'])

    # Standardize the features
    rfm_scaled = scaler.fit_transform(rfm_clusters)
    rfm_scaled_df = pd.DataFrame(rfm_scaled, columns=['Recency', 'Frequency', 'Monetary'])

    logging.info("RFM data successfully scaled and transformed for clustering.")
    return rfm_scaled_df
    
 