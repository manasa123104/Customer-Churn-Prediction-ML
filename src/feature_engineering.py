"""
Feature engineering module for customer churn prediction.
"""

import pandas as pd
import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """Creates and transforms features for churn prediction."""
    
    def __init__(self):
        self.feature_names: List[str] = []
    
    def create_tenure_groups(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create tenure groups/categories."""
        df = df.copy()
        df['tenure_group'] = pd.cut(df['tenure'], 
                                   bins=[0, 12, 24, 36, 48, 60, 100],
                                   labels=['0-12', '13-24', '25-36', '37-48', '49-60', '61+'])
        self.feature_names.append('tenure_group')
        return df
    
    def create_charge_ratios(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create charge-related ratios."""
        df = df.copy()
        
        # Average monthly charge over tenure
        df['avg_monthly_charge'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        # Ratio of monthly to total charges
        df['charge_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)
        
        # Charge per month of tenure
        df['charge_per_tenure'] = df['TotalCharges'] / (df['tenure'] + 1)
        
        self.feature_names.extend(['avg_monthly_charge', 'charge_ratio', 'charge_per_tenure'])
        return df
    
    def create_engagement_score(self, df: pd.DataFrame, 
                               service_cols: List[str] = None) -> pd.DataFrame:
        """Create customer engagement score based on service usage."""
        df = df.copy()
        
        if service_cols is None:
            service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                          'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        # Count active services
        service_counts = 0
        for col in service_cols:
            if col in df.columns:
                service_counts += (df[col] == 'Yes').astype(int)
        
        df['num_services'] = service_counts
        df['engagement_score'] = service_counts / len(service_cols) if service_cols else 0
        
        self.feature_names.extend(['num_services', 'engagement_score'])
        return df
    
    def encode_categorical(self, df: pd.DataFrame, method: str = "label") -> pd.DataFrame:
        """
        Encode categorical variables.
        
        Args:
            df: Input DataFrame
            method: Encoding method (label, binary)
        """
        df = df.copy()
        
        binary_cols = ['Partner', 'Dependents', 'PhoneService', 'PaperlessBilling']
        
        for col in binary_cols:
            if col in df.columns:
                if method == "label":
                    df[col] = df[col].map({'Yes': 1, 'No': 0, 'True': 1, 'False': 0})
                self.feature_names.append(col)
        
        return df
    
    def create_features(self, df: pd.DataFrame, config: Dict) -> pd.DataFrame:
        """
        Create all features based on configuration.
        
        Args:
            df: Input DataFrame
            config: Configuration dictionary
            
        Returns:
            DataFrame with all features
        """
        logger.info("Creating features...")
        
        df = df.copy()
        
        # Handle missing TotalCharges (typically for new customers)
        if 'TotalCharges' in df.columns:
            df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
            df['TotalCharges'].fillna(0, inplace=True)
        
        # Create tenure groups
        if config.get('create_tenure_groups', False):
            df = self.create_tenure_groups(df)
        
        # Create charge ratios
        if config.get('create_charge_ratios', False):
            df = self.create_charge_ratios(df)
        
        # Create engagement score
        if config.get('create_engagement_score', False):
            df = self.create_engagement_score(df)
        
        # Encode categorical
        df = self.encode_categorical(df)
        
        logger.info(f"Created {len(self.feature_names)} additional features")
        return df
    
    def get_feature_names(self) -> List[str]:
        """Get list of created feature names."""
        return self.feature_names

