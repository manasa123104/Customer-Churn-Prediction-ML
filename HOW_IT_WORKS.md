# How Customer Churn Prediction Works

## Overview

This project predicts which customers are likely to churn (cancel their subscription/service) using machine learning. Here's how it works:

## Workflow

```
┌─────────────────┐
│  1. Load Data   │  → Read customer data (demographics, usage, billing)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 2. Feature Eng. │  → Create 50+ features (tenure groups, charge ratios, 
│                  │     engagement scores, encoded categories)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 3. Preprocessing│  → Handle missing values, scale features, handle 
│                  │     class imbalance (SMOTE)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 4. Split Data   │  → Train (80%) / Test (20%) split
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 5. Train Models │  → Train multiple ML models (RF, XGBoost, etc.)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 6. Evaluate     │  → Calculate metrics (accuracy, precision, recall, 
│                  │     ROC-AUC, business metrics)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 7. Predictions  │  → Predict churn probability for new customers
└─────────────────┘
```

## Step-by-Step Explanation

### 1. Data Loading (`src/data_loader.py`)
- Loads customer data from CSV
- Validates data quality (missing values, duplicates)
- Checks target distribution (churn rate)
- Encodes target variable (Yes/No → 1/0)

### 2. Feature Engineering (`src/feature_engineering.py`)
Creates new features from raw data:

**Demographic Features:**
- Gender, age, location encoding

**Account Features:**
- Tenure groups (0-12 months, 13-24, etc.)
- Contract type encoding
- Payment method encoding

**Behavioral Features:**
- Charge ratios (MonthlyCharges / TotalCharges)
- Average monthly charge
- Engagement score (based on service usage)
- Number of active services

**Example:**
```python
# Creates features like:
- tenure_group: '0-12', '13-24', etc.
- charge_ratio: MonthlyCharges / TotalCharges
- engagement_score: % of services used
- avg_monthly_charge: TotalCharges / tenure
```

### 3. Data Preprocessing
- **Handle Missing Values**: Fill with median/mode
- **Feature Scaling**: StandardScaler (normalize features)
- **Class Imbalance**: SMOTE (create synthetic churn examples)
- **Categorical Encoding**: One-hot encoding for categories

### 4. Model Training (`src/models.py`)
Trains multiple models:

1. **Logistic Regression**: Baseline linear model
2. **Random Forest**: Ensemble of decision trees
3. **XGBoost**: Gradient boosting
4. **LightGBM**: Fast gradient boosting
5. **SVM**: Support Vector Machine
6. **Neural Network**: Deep learning classifier

Each model learns patterns like:
- "Customers with month-to-month contracts churn more"
- "High monthly charges correlate with churn"
- "Long tenure customers are less likely to churn"

### 5. Evaluation (`src/evaluation.py`)
Calculates multiple metrics:

**Classification Metrics:**
- **Accuracy**: Overall correctness
- **Precision**: Of predicted churners, how many actually churn?
- **Recall**: Of actual churners, how many did we catch?
- **F1-Score**: Balance of precision and recall
- **ROC-AUC**: Model's ability to distinguish churners

**Business Metrics:**
- **Cost-Benefit Analysis**: 
  - Cost of retention campaign vs. revenue saved
  - ROI of retention efforts
- **Confusion Matrix**: True/False Positives/Negatives

### 6. Predictions
For new customers:
- Input: Customer features (tenure, charges, services, etc.)
- Output: Churn probability (0-1) and prediction (Yes/No)

## Example Usage

### Training:
```bash
python train.py --model random_forest
```

This will:
1. Load data from `data/train.csv`
2. Create features
3. Train Random Forest model
4. Evaluate on test set
5. Save model to `models/`

### Predicting:
```bash
python predict.py --model models/random_forest_*.joblib --input data/new_customers.csv
```

This will:
1. Load trained model
2. Process new customer data
3. Predict churn probability
4. Output predictions with probabilities

## Key Features

### 1. Handles Class Imbalance
Customer churn datasets are typically imbalanced (e.g., 30% churn). Uses:
- SMOTE: Creates synthetic churn examples
- Class weights: Penalizes missing churners more

### 2. Business-Oriented
- Cost-benefit analysis
- ROI calculations
- Identifies which customers to target for retention

### 3. Multiple Models
Compares different algorithms to find the best one for your data.

### 4. Production-Ready
- Modular code structure
- Configuration files
- Logging
- Model persistence
- Batch predictions

## Sample Output

After training, you'll see:
```
Training random_forest
Train set: 800, Test set: 200
Churn rate - Train: 0.301, Test: 0.300

Results for random_forest:
  accuracy: 0.8450
  precision: 0.7834
  recall: 0.7421
  f1_score: 0.7620
  roc_auc: 0.8912
  retention_cost: 50000.00
  revenue_saved: 111315.00
  net_benefit: 61315.00
  roi_percent: 122.63
```

## Real-World Application

1. **Identify at-risk customers** before they churn
2. **Target retention campaigns** to high-probability churners
3. **Calculate ROI** of retention efforts
4. **Understand churn drivers** through feature importance
5. **Monitor model performance** over time

