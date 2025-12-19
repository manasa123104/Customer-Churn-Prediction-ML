"""Quick script to check data outputs."""

import pandas as pd
from pathlib import Path

print("="*60)
print("CHECKING OUTPUTS")
print("="*60)

# Check training data
data_path = Path('data/train.csv')
if data_path.exists():
    df = pd.read_csv(data_path)
    churn_count = (df['Churn'] == 'Yes').sum()
    churn_rate = churn_count / len(df) * 100
    
    print("\n1. TRAINING DATA")
    print("-" * 60)
    print(f"Total customers: {len(df)}")
    print(f"Churned: {churn_count} ({churn_rate:.1f}%)")
    print(f"Active: {len(df) - churn_count} ({100-churn_rate:.1f}%)")
    
    print("\nChurn by Contract Type:")
    print(df.groupby('Contract')['Churn'].apply(
        lambda x: f"{(x=='Yes').mean()*100:.1f}%"
    ))
    
    print("\nFirst 5 customers:")
    print(df.head()[['customerID', 'tenure', 'Contract', 'MonthlyCharges', 'Churn']])
else:
    print("\nNo training data found. Run: python create_sample_data.py")

# Check results
results_dir = Path('results')
if results_dir.exists():
    csv_files = list(results_dir.glob('training_results_*.csv'))
    if csv_files:
        import os
        latest = max(csv_files, key=os.path.getmtime)
        results_df = pd.read_csv(latest)
        print("\n\n2. TRAINING RESULTS")
        print("-" * 60)
        print(f"File: {latest.name}")
        print(results_df.to_string(index=False))
    else:
        print("\n\n2. TRAINING RESULTS")
        print("-" * 60)
        print("No results yet. Run: python train.py")
else:
    print("\n\n2. TRAINING RESULTS")
    print("-" * 60)
    print("No results directory. Run training first.")

# Check models
models_dir = Path('models')
if models_dir.exists():
    model_files = list(models_dir.glob('*.joblib'))
    if model_files:
        print("\n\n3. SAVED MODELS")
        print("-" * 60)
        for mf in sorted(model_files)[:5]:  # Show first 5
            print(f"  {mf.name}")
        if len(model_files) > 5:
            print(f"  ... and {len(model_files)-5} more")
    else:
        print("\n\n3. SAVED MODELS")
        print("-" * 60)
        print("No models yet. Run: python train.py")
else:
    print("\n\n3. SAVED MODELS")
    print("-" * 60)
    print("No models directory. Run training first.")

print("\n" + "="*60)
print("To view interactively, run: python view_outputs.py")
print("="*60)

