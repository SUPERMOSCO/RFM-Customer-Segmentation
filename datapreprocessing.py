import logging
from datetime import datetime
import os
import pandas as pd
import numpy as np


# configure logging for background execution
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)

def fetch_data(csv_file_path):
    """Fetching data from csv file"""
    try:
        #checking if file exists
        if not os.path.exists(csv_file_path):
            logging.error(f" CSV file not found: {csv_file_path}")
            return None
        
        #Reading CSV file
        data = pd.read_csv(csv_file_path)
        logging.info(f"Data Successfully loaded {len(data)} transactions from {csv_file_path}.")
        return data
    
    except Exception as e:
        logging.error(f"Error loading data from CSV: {str(e)}")
        return None



    


def preprocess_data(data):
    """Preprocessing the transaction data with consistency checks."""
    if data is None:
        logging.error("No data available. Please fetch data first.")
        return None
    logging.info("Starting Data Preprocessing...")
    df = data.copy()

    # checking for duplicates
    logging.info("checking for duplicates...")
    tot_duplicates = df.duplicated().sum()
    id_duplicates = df['TransactionID'].duplicated().sum()
    logging.info(f"Duplicate Transactions: {tot_duplicates}")
    logging.info(f"Duplicate TransactionID: {id_duplicates}")
    df = df.drop_duplicates(subset=['TransactionID'])

    #Data consistency check
    logging.info("Checking Data consistency....")
    unique_customer = df['CustomerID'].nunique()
    logging.info(f"Unique customer: {unique_customer}")

    # checking for invalid date
    logging.info("checking date range....")
    df['CustomerDOB'] = pd.to_datetime(df['CustomerDOB'], errors='coerce')

    #Handlingmissing values
    df = df.dropna()

    # Ensure proper datetime format
    df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], errors='coerce')
    return df

def calculate_rfm_metrics(data):
    """Calculate RFM metrics"""
    if data is None:
        logging.info("No data available. Please fetch and preprocess data first.")
        return None
    
    reference_date = data['TransactionDate'].max() + pd.Timedelta(days=1)

    rfm_df = data.groupby('CustomerID').agg({
        'TransactionDate': lambda x: (reference_date - x.max()).days,
        'TransactionID': 'count',
        'TransactionAmount': 'sum'
    }).reset_index()

    rfm_df.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

    # Add customer demographics
    customer_demographics = data.groupby('CustomerID').agg({
        'CustomerDOB': 'first',
        'CustGender' : 'first',
        'CustLocation' : 'first',
        'CustAccountBalance': 'last'
    }).reset_index()

    rfm_df = rfm_df.merge(customer_demographics, on='CustomerID', how='left')
    
    return rfm_df
 
    