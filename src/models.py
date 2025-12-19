"""
Machine learning models for customer churn prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import joblib
import logging

logger = logging.getLogger(__name__)


class ModelTrainer:
    """Handles model training and persistence."""
    
    def __init__(self, model_type: str, config: dict):
        """
        Initialize model trainer.
        
        Args:
            model_type: Type of model (logistic_regression, random_forest, xgboost, 
                       lightgbm, svm, neural_network)
            config: Model configuration
        """
        self.model_type = model_type
        self.config = config
        self.model = None
    
    def build_model(self, input_dim: int = None):
        """Build the specified model."""
        if self.model_type == 'logistic_regression':
            lr_config = self.config.get('logistic_regression', {})
            self.model = LogisticRegression(
                C=lr_config.get('C', 1.0),
                max_iter=lr_config.get('max_iter', 1000),
                penalty=lr_config.get('penalty', 'l2'),
                random_state=self.config.get('random_state', 42),
                class_weight='balanced'
            )
            
        elif self.model_type == 'random_forest':
            rf_config = self.config.get('random_forest', {})
            self.model = RandomForestClassifier(
                n_estimators=rf_config.get('n_estimators', 100),
                max_depth=rf_config.get('max_depth', 20),
                min_samples_split=rf_config.get('min_samples_split', 5),
                min_samples_leaf=rf_config.get('min_samples_leaf', 2),
                random_state=self.config.get('random_state', 42),
                class_weight=rf_config.get('class_weight', 'balanced'),
                n_jobs=-1
            )
            
        elif self.model_type == 'xgboost':
            xgb_config = self.config.get('xgboost', {})
            self.model = XGBClassifier(
                n_estimators=xgb_config.get('n_estimators', 100),
                max_depth=xgb_config.get('max_depth', 6),
                learning_rate=xgb_config.get('learning_rate', 0.1),
                subsample=xgb_config.get('subsample', 0.8),
                random_state=self.config.get('random_state', 42),
                scale_pos_weight=xgb_config.get('scale_pos_weight', 1),
                n_jobs=-1
            )
            
        elif self.model_type == 'lightgbm':
            lgb_config = self.config.get('lightgbm', {})
            self.model = LGBMClassifier(
                n_estimators=lgb_config.get('n_estimators', 100),
                max_depth=lgb_config.get('max_depth', 6),
                learning_rate=lgb_config.get('learning_rate', 0.1),
                num_leaves=lgb_config.get('num_leaves', 31),
                random_state=self.config.get('random_state', 42),
                class_weight=lgb_config.get('class_weight', 'balanced'),
                n_jobs=-1,
                verbose=-1
            )
            
        elif self.model_type == 'svm':
            svm_config = self.config.get('svm', {})
            self.model = SVC(
                C=svm_config.get('C', 1.0),
                kernel=svm_config.get('kernel', 'rbf'),
                gamma=svm_config.get('gamma', 'scale'),
                class_weight=svm_config.get('class_weight', 'balanced'),
                random_state=self.config.get('random_state', 42),
                probability=True
            )
            
        elif self.model_type == 'neural_network':
            if input_dim is None:
                raise ValueError("input_dim required for neural network")
            self.model = self._build_neural_network(input_dim)
        
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"Built {self.model_type} model")
        return self.model
    
    def _build_neural_network(self, input_dim: int) -> Sequential:
        """Build neural network model."""
        nn_config = self.config.get('neural_network', {})
        hidden_layers = nn_config.get('hidden_layers', [64, 32])
        dropout = nn_config.get('dropout', 0.3)
        activation = nn_config.get('activation', 'relu')
        
        model = Sequential()
        model.add(Dense(hidden_layers[0], activation=activation, input_dim=input_dim))
        model.add(Dropout(dropout))
        
        for units in hidden_layers[1:]:
            model.add(Dense(units, activation=activation))
            model.add(Dropout(dropout))
        
        model.add(Dense(1, activation='sigmoid'))
        model.compile(optimizer=Adam(learning_rate=0.001), 
                     loss='binary_crossentropy', 
                     metrics=['accuracy'])
        return model
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: np.ndarray = None, y_val: np.ndarray = None):
        """Train the model."""
        logger.info(f"Training {self.model_type} model...")
        
        if self.model is None:
            if self.model_type == 'neural_network':
                self.build_model(input_dim=X_train.shape[1])
            else:
                self.build_model()
        
        if self.model_type == 'neural_network':
            nn_config = self.config.get('neural_network', {})
            history = self.model.fit(
                X_train, y_train,
                validation_data=(X_val, y_val) if X_val is not None else None,
                epochs=nn_config.get('epochs', 50),
                batch_size=nn_config.get('batch_size', 32),
                verbose=1
            )
            return history
        else:
            self.model.fit(X_train, y_train)
            logger.info(f"{self.model_type} model trained successfully")
            return None
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities."""
        if self.model is None:
            raise ValueError("Model not trained. Call train() first.")
        return self.model.predict_proba(X)[:, 1]  # Return probability of churn
    
    def save_model(self, filepath: str):
        """Save model to disk."""
        if self.model_type == 'neural_network':
            self.model.save(filepath)
        else:
            joblib.dump(self.model, filepath)
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str):
        """Load model from disk."""
        if self.model_type == 'neural_network':
            from tensorflow.keras.models import load_model
            self.model = load_model(filepath)
        else:
            self.model = joblib.load(filepath)
        logger.info(f"Model loaded from {filepath}")

