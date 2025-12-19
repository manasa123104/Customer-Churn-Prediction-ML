"""
Data loading and validation module for customer churn prediction.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """Handles data loading, validation, and basic preprocessing."""
    
    def __init__(self, data_path: str, target_column: str = "Churn", 
                 customer_id_column: str = "customerID"):
        """
        Initialize DataLoader.
        
        Args:
            data_path: Path to CSV file
            target_column: Name of target variable
            customer_id_column: Name of customer ID column
        """
        self.data_path = Path(data_path)
        self.target_column = target_column
        self.customer_id_column = customer_id_column
        self.data: Optional[pd.DataFrame] = None
    
    def load_data(self) -> pd.DataFrame:
        """
        Load data from CSV file.
        
        Returns:
            DataFrame with customer data
        """
        logger.info(f"Loading data from {self.data_path}")
        
        try:
            self.data = pd.read_csv(self.data_path)
            
            if self.data.empty:
                raise ValueError(f"Data file is empty: {self.data_path}")
            
            logger.info(f"Successfully loaded {len(self.data)} records")
            logger.info(f"Columns: {list(self.data.columns)}")
            
            return self.data
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def validate_data(self, df: pd.DataFrame) -> bool:
        """
        Validate data quality.
        
        Args:
            df: DataFrame to validate
            
        Returns:
            True if data is valid
        """
        logger.info("Validating data quality...")
        
        # Check for missing values
        missing = df.isnull().sum()
        if missing.any():
            logger.warning(f"Missing values found:\n{missing[missing > 0]}")
        
        # Check for target column
        if self.target_column not in df.columns:
            logger.error(f"Target column '{self.target_column}' not found")
            return False
        
        # Check target distribution
        if self.target_column in df.columns:
            churn_dist = df[self.target_column].value_counts()
            logger.info(f"Target distribution:\n{churn_dist}")
            churn_rate = df[self.target_column].value_counts(normalize=True)
            logger.info(f"Churn rate: {churn_rate}")
        
        # Check for duplicate customer IDs
        if self.customer_id_column in df.columns:
            duplicates = df[self.customer_id_column].duplicated().sum()
            if duplicates > 0:
                logger.warning(f"{duplicates} duplicate customer IDs found")
        
        logger.info("Data validation completed")
        return True
    
    def get_data(self) -> pd.DataFrame:
        """
        Get processed data (load and validate if needed).
        
        Returns:
            Processed DataFrame
        """
        if self.data is None:
            self.data = self.load_data()
        
        self.validate_data(self.data)
        
        return self.data
    
    def prepare_target(self, df: pd.DataFrame) -> pd.Series:
        """
        Prepare target variable (encode if needed).
        
        Args:
            df: Input DataFrame
            
        Returns:
            Encoded target Series
        """
        if self.target_column not in df.columns:
            raise ValueError(f"Target column '{self.target_column}' not found")
        
        target = df[self.target_column].copy()
        
        # Encode if string (Yes/No, True/False, etc.)
        if target.dtype == 'object':
            target = target.map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0, 
                                'Churn': 1, 'No Churn': 0})
        
        return target

