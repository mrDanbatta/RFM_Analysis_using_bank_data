import pandas as pd
import numpy as np
import logging
from datetime import datetime
import os


def fetch_data(csv_file_path):
    """Fetch data from a CSV file."""
    try:
        #check if the file exists
        if not os.path.exists(csv_file_path):
            raise FileNotFoundError(f"The file {csv_file_path} does not exist.")
            return None
        
        #read the CSV file
        data = pd.read_csv(csv_file_path)
        logging.info(f"Data fetched successfully from {csv_file_path} with {len(data)} transactions.")
        return data
    except Exception as e:
        logging.error(f"Error fetching data: {str(e)}")
        return None
    

def preprocess_data(data):
    """preprocess the data with consistency checks."""
    if data is None:
        logging.error("No data to preprocess.")
        return None
    logging.info("Starting data preprocessing...")
    df = data.copy()

    total_duplicates = df.duplicated().sum()
    transaction_duplicates = df['TransactionID'].duplicated().sum()
    logging.info(f"Total duplicate rows: {total_duplicates}")
    logging.info(f"Duplicate TransactionIDs: {transaction_duplicates}")

    df.drop_duplicates(subset=['TransactionID'])

    unique_customers  = df['CustomerID'].nunique()
    logging.info(f"Unique customers: {unique_customers}")

    df['CustomerDOB'] = pd.to_datetime(df['CustomerDOB'], errors='coerce')

    # Handle missing values
    df = df.dropna()

    # Ensure proper datetime format
    df['TransactionDate'] = pd.to_datetime(df['TransactionDate'], errors='coerce')
    return df


def calculate_rfm_metrics(data):
    """Calculate RFM metrics."""
    if data is None:
        logging.error("No data to calculate RFM metrics.")
        return None
    
     # Reference date for recency calculation
    reference_date = data['TransactionDate'].max() + pd.Timedelta(days=1)
    
    logging.info("Calculating RFM metrics...")
    

    rfm_df = data.groupby('CustomerID').agg({
        'TransactionDate': lambda x: (reference_date - x.max()).days,
        'TransactionID': 'count',
        'TransactionAmount': 'sum'
    }).reset_index()

    rfm_df.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

    # Add Customer demographics
    customer_demographics = data.groupby('CustomerID').agg({
        'CustomerDOB': 'first',
        'CustGender': 'first',
        'CustLocation': 'first',
        'CustAccountBalance': 'last'
    }).reset_index()

    rfm_df = rfm_df.merge(customer_demographics, on='CustomerID', how='left')

    logging.info("RFM metrics calculated successfully.")
    return rfm_df