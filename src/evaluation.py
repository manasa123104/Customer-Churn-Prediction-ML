"""
Evaluation metrics for customer churn prediction.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                            f1_score, roc_auc_score, average_precision_score,
                            confusion_matrix, classification_report)
import logging

logger = logging.getLogger(__name__)


class Evaluator:
    """Computes evaluation metrics for churn predictions."""
    
    @staticmethod
    def calculate_classification_metrics(y_true: np.ndarray, 
                                        y_pred: np.ndarray,
                                        y_proba: np.ndarray = None) -> dict:
        """Calculate standard classification metrics."""
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1_score': f1_score(y_true, y_pred)
        }
        
        if y_proba is not None:
            metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
            metrics['pr_auc'] = average_precision_score(y_true, y_proba)
        
        return metrics
    
    @staticmethod
    def calculate_confusion_matrix_metrics(y_true: np.ndarray, 
                                          y_pred: np.ndarray) -> dict:
        """Calculate confusion matrix and derived metrics."""
        cm = confusion_matrix(y_true, y_pred)
        tn, fp, fn, tp = cm.ravel()
        
        return {
            'confusion_matrix': cm,
            'true_negatives': tn,
            'false_positives': fp,
            'false_negatives': fn,
            'true_positives': tp,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0
        }
    
    @staticmethod
    def calculate_business_metrics(y_true: np.ndarray, 
                                   y_pred: np.ndarray,
                                   cost_per_customer: float = 100,
                                   revenue_per_customer: float = 500,
                                   success_rate: float = 0.3) -> dict:
        """
        Calculate business-oriented metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            cost_per_customer: Cost to retain a customer
            revenue_per_customer: Monthly revenue per customer
            success_rate: Retention campaign success rate
        """
        cm_metrics = Evaluator.calculate_confusion_matrix_metrics(y_true, y_pred)
        
        # Calculate costs and benefits
        # True positives: Successfully identified churners (we intervene)
        tp = cm_metrics['true_positives']
        # False negatives: Missed churners (will churn, we didn't catch)
        fn = cm_metrics['false_negatives']
        # False positives: We thought they'd churn but they wouldn't (wasted retention cost)
        fp = cm_metrics['false_positives']
        
        # Cost of retention campaigns (only for predicted churners)
        retention_cost = (tp + fp) * cost_per_customer
        
        # Revenue saved from successful retentions
        revenue_saved = tp * success_rate * revenue_per_customer
        
        # Revenue lost from missed churners
        revenue_lost = fn * revenue_per_customer
        
        # Net benefit
        net_benefit = revenue_saved - retention_cost
        
        # ROI
        roi = (net_benefit / retention_cost * 100) if retention_cost > 0 else 0
        
        return {
            'retention_cost': retention_cost,
            'revenue_saved': revenue_saved,
            'revenue_lost': revenue_lost,
            'net_benefit': net_benefit,
            'roi_percent': roi
        }
    
    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray,
                 y_proba: np.ndarray = None, 
                 business_config: dict = None) -> dict:
        """Comprehensive evaluation."""
        metrics = {}
        
        # Classification metrics
        class_metrics = self.calculate_classification_metrics(y_true, y_pred, y_proba)
        metrics.update(class_metrics)
        
        # Confusion matrix metrics
        cm_metrics = self.calculate_confusion_matrix_metrics(y_true, y_pred)
        metrics.update(cm_metrics)
        
        # Business metrics
        if business_config:
            biz_metrics = self.calculate_business_metrics(
                y_true, y_pred,
                cost_per_customer=business_config.get('cost_per_customer', 100),
                revenue_per_customer=business_config.get('revenue_per_customer', 500),
                success_rate=business_config.get('retention_success_rate', 0.3)
            )
            metrics.update(biz_metrics)
        
        return metrics

