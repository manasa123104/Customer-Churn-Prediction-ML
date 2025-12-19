"""
Unit tests for feature engineering.
"""

import pytest
import pandas as pd
import numpy as np
from src.feature_engineering import FeatureEngineer


def test_feature_engineering():
    """Test feature creation."""
    # Create sample data
    df = pd.DataFrame({
        'tenure': np.random.randint(0, 72, 100),
        'MonthlyCharges': np.random.uniform(20, 100, 100),
        'TotalCharges': np.random.uniform(100, 5000, 100),
        'OnlineSecurity': np.random.choice(['Yes', 'No'], 100),
        'OnlineBackup': np.random.choice(['Yes', 'No'], 100),
        'Partner': np.random.choice(['Yes', 'No'], 100),
        'Dependents': np.random.choice(['Yes', 'No'], 100)
    })
    
    engineer = FeatureEngineer()
    config = {
        'create_tenure_groups': True,
        'create_charge_ratios': True,
        'create_engagement_score': True
    }
    
    df_features = engineer.create_features(df, config)
    
    assert len(df_features) > 0
    assert len(engineer.get_feature_names()) > 0
    assert 'avg_monthly_charge' in df_features.columns or 'charge_ratio' in df_features.columns

