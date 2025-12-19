"""
Demo script to show how the customer churn prediction workflow works.
This demonstrates the pipeline without requiring all ML dependencies.
"""

import pandas as pd
import numpy as np
from pathlib import Path

print("="*60)
print("CUSTOMER CHURN PREDICTION - WORKFLOW DEMO")
print("="*60)

# Step 1: Load Data
print("\n1. LOADING DATA")
print("-" * 60)
data_path = Path('data/train.csv')
if data_path.exists():
    df = pd.read_csv(data_path)
    print(f"[OK] Loaded {len(df)} customer records")
    print(f"[OK] Columns: {len(df.columns)}")
    print(f"\nDataset Preview:")
    print(df.head(3).to_string())
else:
    print("[ERROR] Data file not found. Run create_sample_data.py first")
    exit(1)

# Step 2: Explore Data
print("\n\n2. DATA EXPLORATION")
print("-" * 60)
churn_count = (df['Churn'] == 'Yes').sum()
churn_rate = churn_count / len(df) * 100
print(f"[OK] Total customers: {len(df)}")
print(f"[OK] Churned customers: {churn_count} ({churn_rate:.1f}%)")
print(f"[OK] Active customers: {len(df) - churn_count} ({100-churn_rate:.1f}%)")

# Step 3: Feature Engineering
print("\n\n3. FEATURE ENGINEERING")
print("-" * 60)

# Create tenure groups
df['tenure_group'] = pd.cut(df['tenure'], 
                           bins=[0, 12, 24, 36, 48, 60, 100],
                           labels=['0-12', '13-24', '25-36', '37-48', '49-60', '61+'])

# Create charge ratio
df['charge_ratio'] = df['MonthlyCharges'] / (df['TotalCharges'] + 1)

# Count services
service_cols = ['OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
                'TechSupport', 'StreamingTV', 'StreamingMovies']
df['num_services'] = df[service_cols].apply(
    lambda x: (x == 'Yes').sum(), axis=1
)

print(f"[OK] Created tenure groups")
print(f"[OK] Created charge_ratio feature")
print(f"[OK] Created num_services feature")
print(f"\nFeature Examples:")
print(df[['tenure', 'tenure_group', 'charge_ratio', 'num_services', 'Churn']].head())

# Step 4: Analyze Churn Patterns
print("\n\n4. CHURN PATTERN ANALYSIS")
print("-" * 60)

print("\nChurn by Contract Type:")
print(df.groupby('Contract')['Churn'].apply(
    lambda x: f"{(x == 'Yes').mean()*100:.1f}%"
))

print("\nChurn by Tenure Group:")
print(df.groupby('tenure_group')['Churn'].apply(
    lambda x: f"{(x == 'Yes').mean()*100:.1f}%"
))

print("\nChurn by Monthly Charges (High vs Low):")
df['high_charges'] = df['MonthlyCharges'] > df['MonthlyCharges'].median()
print(df.groupby('high_charges')['Churn'].apply(
    lambda x: f"{(x == 'Yes').mean()*100:.1f}%"
))

# Step 5: Prepare for ML
print("\n\n5. PREPARING FOR MACHINE LEARNING")
print("-" * 60)

# Encode binary features
df['Partner_encoded'] = (df['Partner'] == 'Yes').astype(int)
df['Dependents_encoded'] = (df['Dependents'] == 'Yes').astype(int)
df['PaperlessBilling_encoded'] = (df['PaperlessBilling'] == 'Yes').astype(int)

# Prepare target
df['Churn_encoded'] = (df['Churn'] == 'Yes').astype(int)

# Select features
feature_cols = ['tenure', 'MonthlyCharges', 'TotalCharges', 
                'charge_ratio', 'num_services',
                'Partner_encoded', 'Dependents_encoded', 'PaperlessBilling_encoded']

X = df[feature_cols].fillna(0)
y = df['Churn_encoded']

print(f"[OK] Selected {len(feature_cols)} features")
print(f"[OK] Features: {', '.join(feature_cols)}")
print(f"[OK] Target encoded: Churn (1=Yes, 0=No)")
print(f"\nFeature Statistics:")
print(X.describe().round(2))

# Step 6: Simulate Model Training (conceptual)
print("\n\n6. MODEL TRAINING (CONCEPTUAL)")
print("-" * 60)
print("In actual training, the pipeline would:")
print("  - Split data: 80% train, 20% test")
print("  - Handle class imbalance with SMOTE")
print("  - Scale features (StandardScaler)")
print("  - Train models (Random Forest, XGBoost, etc.)")
print("  - Evaluate on test set")

train_size = int(len(X) * 0.8)
print(f"\n[OK] Would split: {train_size} train, {len(X) - train_size} test")

# Step 7: Simulate Predictions
print("\n\n7. PREDICTION EXAMPLE")
print("-" * 60)

# Simple rule-based prediction (simulates what ML would learn)
sample_customer = X.iloc[0]
print(f"Sample Customer Features:")
for col, val in sample_customer.items():
    print(f"  {col}: {val}")

# Simple heuristic (in real ML, model learns these patterns)
risk_factors = 0
if sample_customer['tenure'] < 12:
    risk_factors += 1
if sample_customer['MonthlyCharges'] > 70:
    risk_factors += 1
if sample_customer['charge_ratio'] > 0.9:
    risk_factors += 1

churn_probability = min(risk_factors / 3, 1.0) * 0.7 + 0.1  # Simple estimate
print(f"\n[OK] Risk factors detected: {risk_factors}/3")
print(f"[OK] Estimated churn probability: {churn_probability:.2%}")
print(f"[OK] Actual churn status: {'Yes' if y.iloc[0] == 1 else 'No'}")

print("\n\n" + "="*60)
print("WORKFLOW DEMO COMPLETE")
print("="*60)
print("\nTo run actual ML training, use:")
print("  python train.py --model random_forest")
print("\nThis requires: scikit-learn, xgboost, imbalanced-learn")

