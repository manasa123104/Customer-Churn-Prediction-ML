"""
Main training script for customer churn prediction models.
"""

import argparse
import yaml
import numpy as np
import pandas as pd
from pathlib import Path
import logging
from datetime import datetime
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from src.data_loader import DataLoader
from src.feature_engineering import FeatureEngineer
from src.models import ModelTrainer
from src.evaluation import Evaluator

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main():
    parser = argparse.ArgumentParser(description='Train customer churn prediction models')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    parser.add_argument('--model', type=str, default='all',
                       choices=['all', 'logistic_regression', 'random_forest',
                               'xgboost', 'lightgbm', 'svm', 'neural_network'],
                       help='Model to train')
    
    args = parser.parse_args()
    
    # Load configuration
    config = load_config(args.config)
    logger.info(f"Loaded configuration from {args.config}")
    
    # Create directories
    Path(config['paths']['data_dir']).mkdir(exist_ok=True)
    Path(config['paths']['models_dir']).mkdir(exist_ok=True)
    Path(config['paths']['results_dir']).mkdir(exist_ok=True)
    
    # Load data
    loader = DataLoader(
        data_path=config['data']['train_path'],
        target_column=config['data']['target_column'],
        customer_id_column=config['data']['customer_id_column']
    )
    df = loader.get_data()
    logger.info(f"Loaded {len(df)} records")
    
    # Feature engineering
    engineer = FeatureEngineer()
    df_features = engineer.create_features(df, config['features'])
    
    # Prepare target
    y = loader.prepare_target(df_features)
    
    # Separate features and target
    feature_cols = config['features']['numerical_features'] + engineer.get_feature_names()
    # Remove customer ID and target from features
    X = df_features[feature_cols].select_dtypes(include=[np.number])
    
    # Handle missing values
    X = X.fillna(X.median())
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=1 - config['models']['train_test_split'],
        random_state=config['models']['random_state'],
        stratify=y
    )
    
    logger.info(f"Train set: {len(X_train)}, Test set: {len(X_test)}")
    logger.info(f"Churn rate - Train: {y_train.mean():.3f}, Test: {y_test.mean():.3f}")
    
    # Handle class imbalance if configured
    handle_imbalance = config['preprocessing'].get('handle_imbalance', 'none')
    if handle_imbalance == 'smote':
        smote = SMOTE(random_state=config['models']['random_state'])
        X_train, y_train = smote.fit_resample(X_train, y_train)
        logger.info(f"After SMOTE - Train set: {len(X_train)}, Churn rate: {y_train.mean():.3f}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models_to_train = ['logistic_regression', 'random_forest', 'xgboost', 'lightgbm'] \
        if args.model == 'all' else [args.model]
    
    evaluator = Evaluator()
    results = []
    
    for model_type in models_to_train:
        logger.info(f"\n{'='*50}")
        logger.info(f"Training {model_type}")
        logger.info(f"{'='*50}")
        
        try:
            # Initialize and train model
            trainer = ModelTrainer(model_type, config['models'])
            
            if model_type == 'neural_network':
                trainer.train(X_train_scaled, y_train, X_test_scaled, y_test)
                X_test_model = X_test_scaled
            else:
                trainer.train(X_train_scaled, y_train)
                X_test_model = X_test_scaled
            
            # Make predictions
            y_pred = trainer.predict(X_test_model)
            y_proba = trainer.predict_proba(X_test_model)
            
            # Evaluate
            business_config = config.get('evaluation', {}).get('business_metrics', {})
            metrics = evaluator.evaluate(y_test, y_pred, y_proba, 
                                       business_config=config['evaluation'])
            metrics['model'] = model_type
            results.append(metrics)
            
            logger.info(f"\nResults for {model_type}:")
            for key, value in metrics.items():
                if key not in ['model', 'confusion_matrix']:
                    logger.info(f"  {key}: {value:.4f}")
            
            # Save model
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            model_path = Path(config['paths']['models_dir']) / \
                        f"{model_type}_{timestamp}.joblib"
            trainer.save_model(str(model_path))
            
            # Save scaler
            scaler_path = Path(config['paths']['models_dir']) / \
                         f"scaler_{model_type}_{timestamp}.joblib"
            import joblib
            joblib.dump(scaler, scaler_path)
            
        except Exception as e:
            logger.error(f"Error training {model_type}: {e}")
            continue
    
    # Save results
    results_df = pd.DataFrame(results)
    results_path = Path(config['paths']['results_dir']) / \
                   f"training_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    results_df.to_csv(results_path, index=False)
    logger.info(f"\nResults saved to {results_path}")


if __name__ == '__main__':
    main()

