"""
Prediction script for customer churn forecasting.
"""

import argparse
import joblib
import numpy as np
import pandas as pd
import yaml
from pathlib import Path
import logging

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models import ModelTrainer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser(description='Predict customer churn')
    parser.add_argument('--model', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--input', type=str, required=True,
                       help='Path to input CSV file')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to config file')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save predictions')
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Probability threshold for churn classification')
    
    args = parser.parse_args()
    
    config = load_config(args.config)
    
    # Load data
    loader = DataLoader(
        data_path=args.input,
        target_column=config['data']['target_column'],
        customer_id_column=config['data']['customer_id_column']
    )
    df = loader.get_data()
    
    # Feature engineering
    engineer = FeatureEngineer()
    df_features = engineer.create_features(df, config['features'])
    
    # Prepare features
    feature_cols = config['features']['numerical_features'] + engineer.get_feature_names()
    X = df_features[feature_cols].select_dtypes(include=[np.number])
    X = X.fillna(X.median())
    
    # Load scaler
    model_path = Path(args.model)
    scaler_path = model_path.parent / f"scaler_{model_path.stem.split('_')[0]}_{model_path.stem.split('_')[1]}.joblib"
    
    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        X_scaled = scaler.transform(X)
    else:
        logger.warning("Scaler not found, using unscaled features")
        X_scaled = X.values
    
    # Load model and predict
    model_type = model_path.stem.split('_')[0]
    trainer = ModelTrainer(model_type, config['models'])
    trainer.load_model(args.model)
    
    predictions = trainer.predict(X_scaled)
    probabilities = trainer.predict_proba(X_scaled)
    
    # Create results DataFrame
    results = df[[config['data']['customer_id_column']]].copy()
    results['churn_probability'] = probabilities
    results['churn_prediction'] = (probabilities >= args.threshold).astype(int)
    results['churn_label'] = results['churn_prediction'].map({1: 'Yes', 0: 'No'})
    
    # Display summary
    print(f"\n{'='*50}")
    print(f"Churn Prediction Results")
    print(f"{'='*50}")
    print(f"Total customers: {len(results)}")
    print(f"Predicted churners: {results['churn_prediction'].sum()}")
    print(f"Churn rate: {results['churn_prediction'].mean()*100:.2f}%")
    print(f"{'='*50}\n")
    
    # Save results
    if args.output:
        results.to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output}")
    else:
        print(results.head(20))


if __name__ == '__main__':
    main()

