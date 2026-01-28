# 🤖 ACCA Transaction Fraud Detection - ML Model Training & Evaluation

## Overview
This notebook performs comprehensive machine learning model training for fraud detection on ACCA accounting transaction data. It includes extensive EDA, feature engineering, multiple model training, and detailed evaluation to build a production-ready fraud detection system.

## 🎯 Objectives
- Perform comprehensive Exploratory Data Analysis (EDA)
- Engineer features to improve fraud detection
- Handle class imbalance using SMOTE
- Train and compare 7 different ML models
- Evaluate models using multiple metrics
- Identify the best performing model
- Provide deployment recommendations

## 📋 Prerequisites

### Required Libraries
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn
```

### Detailed Installation
```bash
# Core data science libraries
pip install pandas==2.0.3
pip install numpy==1.24.3
pip install matplotlib==3.7.2
pip install seaborn==0.12.2

# Machine learning
pip install scikit-learn==1.3.0

# Handle imbalanced data
pip install imbalanced-learn==0.11.0
```

### Dataset Requirements
- **File**: `acca_transactions.csv`
- **Minimum Rows**: 500+ transactions
- **Required Columns**: 
  - Transaction_ID (unique identifier)
  - Date (datetime format)
  - Account (categorical)
  - Amount (numeric)
  - Type (Credit/Debit)
  - Category (categorical)
  - Fraud (0/1 - target variable)

## 🚀 Getting Started

### For Google Colab
1. Upload dataset to Google Drive
2. Mount drive:
   ```python
   from google.colab import drive
   drive.mount('/content/drive')
   ```
3. Update the file path:
   ```python
   df = pd.read_csv('/content/drive/MyDrive/acca_transactions.csv')
   ```

### For Local Execution
1. Place dataset in notebook directory
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run all cells sequentially

## 📊 Notebook Structure

### 1. Setup & Data Loading (5 minutes)
- Library imports
- Dataset loading and validation
- Initial data inspection

### 2. Exploratory Data Analysis (10-15 minutes)
- **Dataset Overview**: Shape, data types, missing values
- **Statistical Summary**: Descriptive statistics
- **Target Variable Analysis**: Fraud distribution and class imbalance
- **Categorical Features**: Distribution analysis
- **Fraud by Features**: Cross-tabulation analysis
- **Amount Distribution**: Statistical and visual analysis
- **Temporal Analysis**: Fraud patterns over time
- **Correlation Analysis**: Feature relationships

### 3. Feature Engineering (5-10 minutes)
Creates 20+ new features:

#### Amount-Based Features
- `Amount_Log`: Log transformation
- `Amount_Sqrt`: Square root transformation
- `Amount_Squared`: Squared values
- `Amount_Category`: Binned categories (Low, Medium, High, Very High)

#### Time-Based Features
- `Is_Weekend`: Weekend indicator (0/1)
- `Is_MonthStart`: First 5 days of month
- `Is_MonthEnd`: Last 5 days of month
- `Year`, `Month`, `Day`: Temporal components
- `DayOfWeek`: Day of week (0-6)
- `Quarter`: Quarter of year (1-4)

#### Interaction Features
- `Account_Type`: Account + Type combination
- `Type_Category`: Type + Category combination

#### Rolling Statistics (Time Series Features)
- `Rolling_Mean_3`: 3-day rolling average
- `Rolling_Std_3`: 3-day rolling standard deviation
- `Rolling_Max_5`: 5-day rolling maximum
- `Rolling_Min_5`: 5-day rolling minimum

#### Statistical Features
- `Amount_ZScore`: Standardized amount
- `Amount_Deviation`: Absolute deviation from mean

#### Account Aggregations
- `Account_Avg_Amount`: Average amount per account
- `Account_Std_Amount`: Standard deviation per account
- `Account_Txn_Count`: Transaction count per account
- `Amount_vs_Account_Avg`: Ratio to account average

### 4. Data Preprocessing (5 minutes)
- Feature selection
- Label encoding for categorical variables
- Train-test split (70-30)
- SMOTE for handling class imbalance
- Feature scaling using StandardScaler

### 5. Model Training (10-15 minutes)
Trains 7 different models:

| Model | Description | Best For |
|-------|-------------|----------|
| **Logistic Regression** | Linear classifier | Baseline, interpretability |
| **Decision Tree** | Rule-based classifier | Interpretability |
| **Random Forest** | Ensemble of decision trees | High accuracy, feature importance |
| **Gradient Boosting** | Sequential ensemble | Highest accuracy |
| **Naive Bayes** | Probabilistic classifier | Fast predictions |
| **SVM** | Support vector machine | Non-linear patterns |
| **K-Nearest Neighbors** | Instance-based learning | Local patterns |

### 6. Model Evaluation (5-10 minutes)
Comprehensive evaluation using:

#### Performance Metrics
- **Accuracy**: Overall correctness
- **Precision**: Correct fraud predictions / Total fraud predictions
- **Recall**: Detected frauds / Total actual frauds
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under ROC curve

#### Visualizations
- Model performance comparison charts
- Confusion matrices for all models
- ROC curves
- Precision-Recall curves

### 7. Feature Importance Analysis (5 minutes)
- Random Forest feature importance
- Gradient Boosting feature importance
- Top 15 most important features
- Feature importance visualizations

### 8. Final Model Selection (5 minutes)
- Best model identification based on F1-Score
- Cross-validation analysis (5-fold)
- Performance interpretation
- Confusion matrix for best model

### 9. Conclusions & Recommendations (5 minutes)
- Model performance summary
- Key findings from EDA
- Deployment recommendations
- Monitoring and maintenance guidelines
- Business impact analysis

## 📈 Output Files

The notebook generates three CSV files:

### 1. model_comparison_results.csv
Contains performance metrics for all models:
- Model name
- Accuracy, Precision, Recall, F1-Score, ROC-AUC

### 2. feature_importance.csv
Lists all features with importance scores:
- Feature name
- Importance value (Random Forest)

### 3. model_predictions.csv
Test set predictions from best model:
- True labels
- Predicted labels
- Prediction probabilities

## 🎨 Visualizations

The notebook includes 15+ visualizations:
- Fraud distribution charts
- Categorical feature distributions
- Fraud by categorical features
- Amount distribution analysis
- Temporal fraud patterns
- Correlation heatmap
- Model performance comparison (4 charts)
- Confusion matrices (7 models)
- ROC curves (all models)
- Precision-Recall curves (all models)
- Feature importance charts (2)

## ⚙️ Customization Options

### Adjust Train-Test Split
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3,  # Change to 0.2 for 80-20 split
    random_state=RANDOM_STATE, 
    stratify=y
)
```

### Modify SMOTE Strategy
```python
# Oversample minority class
smote = SMOTE(random_state=RANDOM_STATE, sampling_strategy=0.5)  # Adjust ratio

# Or use SMOTE + Undersampling
from imblearn.combine import SMOTEENN
smote_enn = SMOTEENN(random_state=RANDOM_STATE)
X_train_balanced, y_train_balanced = smote_enn.fit_resample(X_train, y_train)
```

### Tune Model Hyperparameters
```python
# Example: Random Forest tuning
from sklearn.model_selection import GridSearchCV

param_grid = {
    'n_estimators': [50, 100, 200],
    'max_depth': [5, 10, 15],
    'min_samples_split': [2, 5, 10]
}

grid_search = GridSearchCV(
    RandomForestClassifier(random_state=RANDOM_STATE),
    param_grid, cv=5, scoring='f1'
)
grid_search.fit(X_train_scaled, y_train_balanced)
best_rf = grid_search.best_estimator_
```

### Add More Models
```python
# Example: XGBoost
import xgboost as xgb

xgb_model = xgb.XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    random_state=RANDOM_STATE
)
xgb_model.fit(X_train_scaled, y_train_balanced)
```

### Custom Feature Engineering
```python
# Add your own features
df_model['Custom_Feature'] = (df_model['Amount'] > 3000).astype(int)
df_model['Interaction_Feature'] = df_model['Amount'] * df_model['Is_Weekend']
```

## 📊 Model Selection Guide

### When to Use Each Model

**Logistic Regression**
- ✅ Need interpretability
- ✅ Linear relationships
- ✅ Fast predictions
- ❌ Non-linear patterns

**Decision Tree**
- ✅ Maximum interpretability
- ✅ No feature scaling needed
- ✅ Handles non-linearity
- ❌ Prone to overfitting

**Random Forest** (Recommended)
- ✅ High accuracy
- ✅ Feature importance
- ✅ Handles non-linearity
- ✅ Robust to outliers
- ⚠️ Slower predictions

**Gradient Boosting** (Best Performance)
- ✅ Highest accuracy
- ✅ Excellent for imbalanced data
- ✅ Feature importance
- ❌ Slowest training
- ❌ More complex tuning

**Naive Bayes**
- ✅ Very fast
- ✅ Works with small datasets
- ✅ Probabilistic output
- ❌ Assumes feature independence

**SVM**
- ✅ Effective in high dimensions
- ✅ Good for non-linear data
- ❌ Slow on large datasets
- ❌ Requires feature scaling

**K-Nearest Neighbors**
- ✅ No training phase
- ✅ Works well for local patterns
- ❌ Slow predictions
- ❌ Sensitive to feature scale

## 🔍 Performance Metrics Interpretation

### Accuracy
- **Definition**: (TP + TN) / Total
- **Use**: Overall correctness
- **Caution**: Misleading with imbalanced data

### Precision
- **Definition**: TP / (TP + FP)
- **Use**: How many flagged transactions are actually fraud
- **Goal**: Minimize false alarms

### Recall (Sensitivity)
- **Definition**: TP / (TP + FN)
- **Use**: How many actual frauds are detected
- **Goal**: Catch all fraudulent transactions

### F1-Score
- **Definition**: 2 × (Precision × Recall) / (Precision + Recall)
- **Use**: Balance between precision and recall
- **Goal**: Primary metric for model selection

### ROC-AUC
- **Definition**: Area under ROC curve
- **Use**: Overall discrimination ability
- **Range**: 0.5 (random) to 1.0 (perfect)

## 💡 Best Practices

### 1. Data Quality
- ✅ Remove duplicates
- ✅ Handle missing values
- ✅ Validate date ranges
- ✅ Check for outliers

### 2. Feature Engineering
- ✅ Create domain-specific features
- ✅ Use temporal features
- ✅ Engineer interaction features
- ✅ Test feature importance

### 3. Model Training
- ✅ Use cross-validation
- ✅ Handle class imbalance
- ✅ Scale features
- ✅ Set random seeds

### 4. Model Evaluation
- ✅ Use multiple metrics
- ✅ Analyze confusion matrix
- ✅ Check ROC and PR curves
- ✅ Validate on hold-out set

### 5. Deployment
- ✅ Save trained model
- ✅ Document preprocessing steps
- ✅ Set prediction thresholds
- ✅ Monitor performance

## 🐛 Troubleshooting

### Common Issues

**Issue**: "MemoryError during SMOTE"
```python
# Solution: Reduce SMOTE ratio
smote = SMOTE(sampling_strategy=0.3)  # Instead of 1.0
```

**Issue**: "Model training too slow"
```python
# Solution: Reduce data or model complexity
X_train_sample = X_train.sample(n=10000, random_state=42)
# Or reduce model parameters
rf = RandomForestClassifier(n_estimators=50, max_depth=5)
```

**Issue**: "Poor model performance"
```python
# Solutions:
# 1. Add more features
# 2. Tune hyperparameters
# 3. Try different algorithms
# 4. Check for data leakage
# 5. Validate data quality
```

**Issue**: "Class imbalance not resolved"
```python
# Try different strategies:
# 1. Adjust SMOTE ratio
# 2. Use class weights
# 3. Try SMOTEENN or SMOTETomek
# 4. Ensemble methods with balanced bagging
```

## 📚 Additional Resources

- [Scikit-learn Documentation](https://scikit-learn.org/)
- [Imbalanced-learn Guide](https://imbalanced-learn.org/)
- [Feature Engineering Book](https://www.oreilly.com/library/view/feature-engineering-for/9781491953235/)
- [Model Selection Guide](https://scikit-learn.org/stable/tutorial/machine_learning_map/)

## 🚀 Deployment Checklist

Before deploying to production:

- [ ] Model achieves target F1-Score (> 0.85)
- [ ] Cross-validation shows stable performance
- [ ] Feature importance is documented
- [ ] Preprocessing pipeline is saved
- [ ] Prediction thresholds are set
- [ ] Monitoring system is in place
- [ ] Fallback procedures are defined
- [ ] Documentation is complete

## 📊 Expected Results

With the provided dataset, you should expect:
- **Training Time**: 5-20 minutes (depending on hardware)
- **Best Model F1-Score**: 0.85-0.95
- **ROC-AUC**: 0.90-0.98
- **Top Features**: Amount-based and temporal features

## 🤝 Model Improvement Tips

1. **Collect More Data**: More samples improve performance
2. **Feature Engineering**: Add domain-specific features
3. **Hyperparameter Tuning**: Use GridSearchCV or RandomizedSearchCV
4. **Ensemble Methods**: Combine multiple models
5. **Deep Learning**: Try neural networks for complex patterns
6. **Feature Selection**: Remove irrelevant features
7. **Data Augmentation**: Synthetic data generation
8. **Domain Expertise**: Consult fraud investigators

## ⚖️ Ethical Considerations

- **Fairness**: Ensure model doesn't discriminate
- **Transparency**: Document model decisions
- **Privacy**: Handle sensitive data carefully
- **Accountability**: Human review of predictions
- **Bias**: Monitor for systematic errors

## 📧 Support

For questions or issues:
1. Check troubleshooting section
2. Review dataset format
3. Verify all dependencies
4. Test with sample data
5. Check console outputs for errors

---

**Version**: 1.0  
**Last Updated**: January 2026  
**Author**: ML Fraud Detection System  
**License**: MIT  
**Estimated Runtime**: 45-60 minutes  
**Required Expertise**: Intermediate Python, Basic ML Knowledge
