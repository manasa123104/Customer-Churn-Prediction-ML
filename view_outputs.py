"""
View outputs and results from the Customer Churn Prediction system.
"""

import pandas as pd
from pathlib import Path
import os
from datetime import datetime

def view_training_results():
    """View training results from CSV files."""
    results_dir = Path('results')
    
    if not results_dir.exists():
        print("No results directory found.")
        return
    
    csv_files = list(results_dir.glob('training_results_*.csv'))
    
    if not csv_files:
        print("No training results found.")
        print("Run training first: python train.py --model random_forest")
        return
    
    # Get most recent file
    latest_file = max(csv_files, key=os.path.getmtime)
    
    print("="*60)
    print("TRAINING RESULTS")
    print("="*60)
    print(f"File: {latest_file.name}")
    print(f"Last modified: {datetime.fromtimestamp(os.path.getmtime(latest_file))}")
    print()
    
    df = pd.read_csv(latest_file)
    
    print("Model Performance:")
    print("-" * 60)
    print(df.to_string(index=False))
    print()
    
    # Find best model
    if 'roc_auc' in df.columns:
        best_model = df.loc[df['roc_auc'].idxmax()]
        print("Best Model (by ROC-AUC):")
        print(f"  Model: {best_model['model']}")
        print(f"  Accuracy: {best_model.get('accuracy', 'N/A'):.4f}")
        print(f"  ROC-AUC: {best_model.get('roc_auc', 'N/A'):.4f}")
        print(f"  F1-Score: {best_model.get('f1_score', 'N/A'):.4f}")
        
        if 'roi_percent' in best_model:
            print(f"  ROI: {best_model['roi_percent']:.2f}%")

def view_models():
    """View saved models."""
    models_dir = Path('models')
    
    if not models_dir.exists():
        print("No models directory found.")
        return
    
    model_files = list(models_dir.glob('*.joblib'))
    
    if not model_files:
        print("No trained models found.")
        print("Train models first: python train.py")
        return
    
    print("="*60)
    print("SAVED MODELS")
    print("="*60)
    
    for model_file in sorted(model_files):
        size_mb = os.path.getsize(model_file) / (1024 * 1024)
        mod_time = datetime.fromtimestamp(os.path.getmtime(model_file))
        print(f"  {model_file.name}")
        print(f"    Size: {size_mb:.2f} MB")
        print(f"    Modified: {mod_time}")
        print()

def view_data_summary():
    """View summary of training data."""
    data_path = Path('data/train.csv')
    
    if not data_path.exists():
        print("No training data found.")
        print("Create sample data: python create_sample_data.py")
        return
    
    print("="*60)
    print("DATA SUMMARY")
    print("="*60)
    
    df = pd.read_csv(data_path)
    
    print(f"Total records: {len(df)}")
    print(f"Columns: {len(df.columns)}")
    
    if 'Churn' in df.columns:
        churn_count = (df['Churn'] == 'Yes').sum()
        churn_rate = churn_count / len(df) * 100
        print(f"Churned customers: {churn_count} ({churn_rate:.1f}%)")
        print(f"Active customers: {len(df) - churn_count} ({100-churn_rate:.1f}%)")
    
    print()
    print("First 5 rows:")
    print(df.head().to_string())
    print()

def view_predictions(pred_file=None):
    """View prediction results."""
    if pred_file:
        pred_path = Path(pred_file)
    else:
        # Look for most recent prediction file
        pred_path = Path('predictions.csv')
        if not pred_path.exists():
            print("No predictions file found.")
            print("Run predictions: python predict.py --model <model_path> --input <data> --output predictions.csv")
            return
    
    if not pred_path.exists():
        print(f"File not found: {pred_path}")
        return
    
    print("="*60)
    print("PREDICTIONS")
    print("="*60)
    print(f"File: {pred_path.name}")
    print()
    
    df = pd.read_csv(pred_path)
    
    if 'churn_prediction' in df.columns:
        churn_count = df['churn_prediction'].sum()
        churn_rate = churn_count / len(df) * 100
        print(f"Total customers: {len(df)}")
        print(f"Predicted churners: {churn_count} ({churn_rate:.1f}%)")
        print()
    
    print("Top 20 predictions:")
    print(df.head(20).to_string(index=False))
    print()
    
    if 'churn_probability' in df.columns:
        print("High Risk Customers (probability > 0.7):")
        high_risk = df[df['churn_probability'] > 0.7].sort_values('churn_probability', ascending=False)
        print(high_risk.to_string(index=False))
        print()

def main():
    """Main menu."""
    print("\n" + "="*60)
    print("CUSTOMER CHURN PREDICTION - OUTPUT VIEWER")
    print("="*60)
    print()
    
    while True:
        print("\nWhat would you like to view?")
        print("  1. Training Results")
        print("  2. Saved Models")
        print("  3. Data Summary")
        print("  4. Predictions")
        print("  5. View All")
        print("  6. Exit")
        
        choice = input("\nEnter choice (1-6): ").strip()
        
        if choice == '1':
            view_training_results()
        elif choice == '2':
            view_models()
        elif choice == '3':
            view_data_summary()
        elif choice == '4':
            pred_file = input("Enter prediction file path (or press Enter for predictions.csv): ").strip()
            view_predictions(pred_file if pred_file else None)
        elif choice == '5':
            view_data_summary()
            view_training_results()
            view_models()
        elif choice == '6':
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1-6.")

if __name__ == '__main__':
    main()

