# How to Check Outputs

This guide shows you different ways to check and view outputs from the Customer Churn Prediction system.

## 1. Demo Output (Already Run)

The demo we just ran shows:
- **Console Output**: Results printed directly in the terminal
- **Pattern Analysis**: Shows churn rates by contract type, tenure, charges

To view it again:
```bash
python demo_workflow.py
```

## 2. Training Outputs (When Running ML Models)

### A. Console Output

When you run `python train.py`, you'll see:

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

### B. Saved Results File

Results are saved to CSV in `results/` directory:

```bash
# View results
cd results
dir  # or ls on Linux/Mac
cat training_results_*.csv  # or type on Windows
```

Or open in Excel/Python:
```python
import pandas as pd
df = pd.read_csv('results/training_results_20241218_201500.csv')
print(df)
```

### C. Saved Models

Trained models are saved in `models/` directory:
- `random_forest_YYYYMMDD_HHMMSS.joblib`
- `scaler_random_forest_YYYYMMDD_HHMMSS.joblib`

## 3. Prediction Outputs

### A. Console Output

When you run `python predict.py`, you'll see:

```
==================================================
Churn Prediction Results
==================================================
Total customers: 100
Predicted churners: 25
Churn rate: 25.00%
==================================================

customerID  churn_probability  churn_prediction  churn_label
CUST00001              0.23                   0           No
CUST00002              0.78                   1          Yes
...
```

### B. Saved Predictions CSV

Predictions are saved to a CSV file (if --output specified):

```python
import pandas as pd
predictions = pd.read_csv('predictions.csv')
print(predictions.head(20))
```

## 4. Quick Output Viewer Script

We'll create a script to view all outputs easily!

