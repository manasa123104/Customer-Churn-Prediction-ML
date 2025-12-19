"""
Create sample customer churn dataset for testing.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Set random seed for reproducibility
np.random.seed(42)

# Number of samples
n_samples = 1000

# Create sample data
data = {
    'customerID': [f'CUST{i:05d}' for i in range(1, n_samples + 1)],
    
    # Demographics
    'gender': np.random.choice(['Male', 'Female'], n_samples),
    'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.84, 0.16]),
    'Partner': np.random.choice(['Yes', 'No'], n_samples),
    'Dependents': np.random.choice(['Yes', 'No'], n_samples),
    
    # Account info
    'tenure': np.random.randint(0, 73, n_samples),
    'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
    'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples),
    'InternetService': np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22]),
    
    # Services
    'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples),
    
    # Contract & Payment
    'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], 
                                 n_samples, p=[0.55, 0.21, 0.24]),
    'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples),
    'PaymentMethod': np.random.choice(['Electronic check', 'Mailed check', 
                                      'Bank transfer (automatic)', 
                                      'Credit card (automatic)'], n_samples),
    
    # Charges
    'MonthlyCharges': np.random.uniform(18.25, 118.75, n_samples).round(2),
}

df = pd.DataFrame(data)

# Calculate TotalCharges based on tenure and monthly charges
df['TotalCharges'] = (df['tenure'] * df['MonthlyCharges']).round(2)

# Create churn based on some logical patterns (simulate real behavior)
churn_prob = []

for idx, row in df.iterrows():
    prob = 0.1  # Base probability
    
    # Higher churn for month-to-month
    if row['Contract'] == 'Month-to-month':
        prob += 0.25
    
    # Higher churn for no internet service
    if row['InternetService'] == 'No':
        prob += 0.15
    
    # Higher churn for electronic check payment
    if row['PaymentMethod'] == 'Electronic check':
        prob += 0.1
    
    # Higher churn for low tenure
    if row['tenure'] < 12:
        prob += 0.2
    elif row['tenure'] < 24:
        prob += 0.1
    
    # Higher churn for high monthly charges
    if row['MonthlyCharges'] > 80:
        prob += 0.1
    
    # Lower churn for longer contracts
    if row['Contract'] == 'Two year':
        prob -= 0.2
    
    # Lower churn for automatic payment
    if 'automatic' in row['PaymentMethod']:
        prob -= 0.1
    
    churn_prob.append(min(max(prob, 0), 1))

df['Churn'] = (np.random.random(n_samples) < churn_prob).astype(int)
df['Churn'] = df['Churn'].map({1: 'Yes', 0: 'No'})

# Create data directory
Path('data').mkdir(exist_ok=True)

# Save to CSV
df.to_csv('data/train.csv', index=False)
print(f"Sample dataset created with {len(df)} records")
print(f"Churn rate: {(df['Churn'] == 'Yes').mean()*100:.2f}%")
print(f"Saved to: data/train.csv")
print(f"\nDataset shape: {df.shape}")
print(f"\nFirst few rows:")
print(df.head())

