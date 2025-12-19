# Quick Start Guide - Checking Outputs

## Quick Ways to Check Outputs

### 1. View Demo Results (Already Available)

```bash
python demo_workflow.py
```

Shows:
- Data loading
- Feature engineering
- Churn patterns
- Sample predictions

### 2. Use Output Viewer (Easiest Way)

```bash
python view_outputs.py
```

Interactive menu to view:
- Training results
- Saved models
- Data summary
- Predictions

### 3. Direct File Access

**View training data:**
```bash
# Windows
type data\train.csv

# Or open in Excel/Python
python -c "import pandas as pd; print(pd.read_csv('data/train.csv').head())"
```

**View training results (after training):**
```bash
# List result files
dir results

# View latest results
python -c "import pandas as pd; from pathlib import Path; files = list(Path('results').glob('*.csv')); print(pd.read_csv(max(files, key=lambda x: x.stat().st_mtime)))"
```

**View predictions (after predicting):**
```bash
# If you saved predictions
python -c "import pandas as pd; print(pd.read_csv('predictions.csv'))"
```

## What Each Output Shows

### Demo Output
- Number of customers
- Churn rate
- Features created
- Churn patterns by contract type, tenure, etc.

### Training Results
- Model performance metrics (accuracy, precision, recall, F1, ROC-AUC)
- Business metrics (ROI, cost-benefit analysis)
- Comparison across different models

### Predictions
- Customer IDs
- Churn probability (0-1)
- Churn prediction (Yes/No)
- Risk level

## Example: View Current Data

Right now, you can check:

1. **View sample data:**
   ```bash
   python view_outputs.py
   # Choose option 3 (Data Summary)
   ```

2. **Or directly:**
   ```bash
   python -c "import pandas as pd; df = pd.read_csv('data/train.csv'); print(f'Total: {len(df)}'); print(f'Churn rate: {(df[\"Churn\"]==\"Yes\").mean()*100:.1f}%'); print(df.head())"
   ```

