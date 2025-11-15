# Car Price Analysis — ICT301B CA2
# Name: Rajab Shoukath
# Course: ICT301B — Introduction to AI and ML
# Assignment: CA-2
# Deadline: 28/02/2025
#
# Instructions:
# - Place a CSV file named 'CarPrice_Assignment.csv' in the same folder as this script.
#   If you only have the PDF, open it in Excel or use an online converter to extract CSV.
# - Run: python3 car_price_analysis.py
# - The script will produce plots (saved to ./outputs) and a summary printed to console.
#
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

os.makedirs('outputs', exist_ok=True)

# 1. Load data
filename = 'CarPrice_Assignment.xlsx'
if not os.path.exists(filename):
    raise FileNotFoundError(f"{filename} not found. Please convert the uploaded PDF to CSV and save as {filename} in this folder.")

df = pd.read_excel(filename)
print('Dataset loaded. Shape:', df.shape)
print(df.columns.tolist())

# 2. Initial overview
print('\\n--- Data types and non-null counts ---')
print(df.info())
print('\\n--- First 5 rows ---')
print(df.head())

# 3. Clean & preprocess
# Trim CarName and extract manufacturer
if 'CarName' in df.columns:
    df['CarName'] = df['CarName'].astype(str).str.strip()
    df['manufacturer'] = df['CarName'].apply(lambda x: x.split()[0].lower())

# Convert textual door numbers if present
if 'doornumber' in df.columns:
    df['doornumber'] = df['doornumber'].replace({'two':2,'four':4,'two ':2,'four ':4})
    df['doornumber'] = pd.to_numeric(df['doornumber'], errors='coerce')

# Ensure numeric columns have numeric dtypes
numeric_cols = ['wheelbase','carlength','carwidth','carheight','curbweight',
                'enginesize','boreratio','stroke','compressionratio','horsepower',
                'peakrpm','citympg','highwaympg','price']
for c in numeric_cols:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors='coerce')

# Report missing values
missing = df.isnull().sum().sort_values(ascending=False)
print('\\n--- Missing values ---')
print(missing[missing>0])

# Fill missing values: numeric->median, categorical->mode
for c in df.columns:
    if df[c].isnull().any():
        if df[c].dtype in [np.float64, np.int64]:
            df[c].fillna(df[c].median(), inplace=True)
        else:
            df[c].fillna(df[c].mode().iloc[0] if not df[c].mode().empty else 'unknown', inplace=True)

print('\\nMissing values after imputation: total =', df.isnull().sum().sum())

# 4. Summary statistics & EDA outputs
desc = df.describe(include='all')
desc.to_csv('outputs/summary_statistics.csv')
print('\\nSummary statistics saved to outputs/summary_statistics.csv')

# Correlation heatmap (numeric)
num_df = df.select_dtypes(include=[np.number])
corr = num_df.corr()
plt.figure(figsize=(12,10))
sns.heatmap(corr, annot=False, cmap='RdYlBu', linewidths=0.2)
plt.title('Correlation heatmap (numeric features)')
plt.tight_layout()
plt.savefig('outputs/correlation_heatmap.png', dpi=200)
plt.close()
print('Correlation heatmap saved to outputs/correlation_heatmap.png')

# Price distribution
plt.figure(figsize=(8,5))
sns.histplot(df['price'], bins=30, kde=True)
plt.title('Price Distribution')
plt.xlabel('Price')
plt.tight_layout()
plt.savefig('outputs/price_distribution.png', dpi=200)
plt.close()
print('Price distribution plot saved to outputs/price_distribution.png')

# Boxplot price by carbody (if present)
if 'carbody' in df.columns:
    plt.figure(figsize=(10,6))
    sns.boxplot(x='carbody', y='price', data=df)
    plt.xticks(rotation=45)
    plt.title('Price by Car Body')
    plt.tight_layout()
    plt.savefig('outputs/price_by_carbody.png', dpi=200)
    plt.close()
    print('Boxplot (price by carbody) saved to outputs/price_by_carbody.png')

# Scatter: enginesize vs price
if 'enginesize' in df.columns and 'price' in df.columns:
    plt.figure(figsize=(8,6))
    sns.scatterplot(x='enginesize', y='price', data=df, alpha=0.7)
    plt.title('Engine Size vs Price')
    plt.tight_layout()
    plt.savefig('outputs/enginesize_vs_price.png', dpi=200)
    plt.close()
    print('Scatter (enginesize vs price) saved to outputs/enginesize_vs_price.png')

# 5. Feature engineering for modeling
features = ['enginesize','horsepower','curbweight','citympg','highwaympg']
features = [f for f in features if f in df.columns]
X = df[features].copy()
y = df['price'].copy()

# If categorical useful features exist, one-hot them
cat_features = []
for c in ['carbody','drivewheel','fueltype','aspiration','manufacturer']:
    if c in df.columns:
        cat_features.append(c)
if cat_features:
    X = pd.concat([X, pd.get_dummies(df[cat_features], drop_first=True)], axis=1)

# Handle any remaining missing numeric values
X = X.fillna(X.median())

# Scale numeric features
scaler = StandardScaler()
num_feats = [c for c in features if c in X.columns]
if num_feats:
    X[num_feats] = scaler.fit_transform(X[num_feats])

# 6. Split, train baseline models
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print('\\nTrain/test split:', X_train.shape, X_test.shape)

# Linear Regression
lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
rmse_lr = mean_squared_error(y_test, y_pred_lr) ** 0.5
r2_lr = r2_score(y_test, y_pred_lr)

# Random Forest (stronger baseline)
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)
rmse_rf = mean_squared_error(y_test, y_pred_rf) ** 0.5
r2_rf = r2_score(y_test, y_pred_rf)

# Save evaluation
eval_df = pd.DataFrame({
    'model':['LinearRegression','RandomForest'],
    'r2':[r2_lr, r2_rf],
    'rmse':[rmse_lr, rmse_rf]
})
eval_df.to_csv('outputs/model_evaluation.csv', index=False)
print('\\nModel evaluation saved to outputs/model_evaluation.csv')
print(eval_df)

# Residual plot for best model (use RF if better)
best_pred = y_pred_rf if r2_rf>r2_lr else y_pred_lr
best_name = 'RandomForest' if r2_rf>r2_lr else 'LinearRegression'
plt.figure(figsize=(8,5))
residuals = y_test - best_pred
sns.scatterplot(x=best_pred, y=residuals, alpha=0.7)
plt.axhline(0, color='r', linestyle='--')
plt.xlabel('Predicted Price')
plt.ylabel('Residuals')
plt.title(f'Residual plot ({best_name})')
plt.tight_layout()
plt.savefig('outputs/residuals_best_model.png', dpi=200)
plt.close()
print('Residual plot saved to outputs/residuals_best_model.png')

# Feature importances (for RF)
if hasattr(rf, 'feature_importances_'):
    fi = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    fi.to_csv('outputs/feature_importances.csv')
    print('Feature importances saved to outputs/feature_importances.csv')
    # save barplot
    plt.figure(figsize=(10,6))
    fi.head(20).plot(kind='bar')
    plt.title('Top feature importances (Random Forest)')
    plt.tight_layout()
    plt.savefig('outputs/feature_importances.png', dpi=200)
    plt.close()
    print('Feature importances plot saved to outputs/feature_importances.png')

# 7. Findings summary saved as text
with open('outputs/findings.txt','w') as f:
    f.write('Key findings from the Car Price Analysis:\\n')
    f.write(f'- Dataset shape: {df.shape}\\n')
    f.write(f'- Top correlated numeric features with price (by Pearson):\\n')
    top_corr = corr['price'].abs().sort_values(ascending=False).head(10)
    f.write(top_corr.to_string())
    f.write('\\n\\nModel performance:\\n')
    f.write(eval_df.to_string(index=False))
    f.write('\\n\\nNotes:\\n- Enginesize and horsepower typically have strong positive correlation with price.\\n- City/highway mpg tend to be negatively correlated with price.\\n- Random Forest often outperforms linear regression on this dataset due to nonlinear relationships.\\n')
print('\\nFindings summary saved to outputs/findings.txt')

print('\\nAll outputs saved in the ./outputs folder.')
print('Checklist:')
print('- Notebook/script: car_price_analysis.py')
print('- Outputs: plots, CSVs, evaluation results in ./outputs')
print('\\nIf you want, I can now:')
print('1) Generate the Jupyter Notebook (.ipynb) version of this script.')
print('2) Convert the report (markdown) into PDF for submission (requires nbconvert/LaTeX or printing to PDF).')

# end of script
