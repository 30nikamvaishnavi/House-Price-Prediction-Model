"""
House Price Prediction Model
=============================
Linear Regression on Housing Dataset (Housing.csv)
- Train Linear Regression model
- Predict house prices
- Evaluate R² score
- Plot predicted vs actual value
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

print("=" * 70)
print("HOUSE PRICE PREDICTION — LINEAR REGRESSION")
print("=" * 70)

# ============================================================
# STEP 1: Load dataset from local CSV
# ============================================================
print("\n[1] Loading Housing dataset from CSV...")
df = pd.read_csv("Housing.csv")
print(f"    Dataset loaded! Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"    Columns: {list(df.columns)}")

# ============================================================
# STEP 2: Explore dataset
# ============================================================
print("\n[2] Exploring dataset...")
print(f"\n    First 5 rows:")
print(df.head().to_string())
print(f"\n    Data types:")
print(df.dtypes.to_string())
print(f"\n    Basic stats:")
print(df.describe().to_string())

target_col = 'price'
print(f"\n    Target column: '{target_col}'")

# ============================================================
# STEP 3: Preprocess — encode categoricals
# ============================================================
print(f"\n[3] Preprocessing data...")

df_encoded = df.copy()

# Binary categorical columns (yes/no -> 1/0)
binary_cols = ['mainroad', 'guestroom', 'basement', 'hotwaterheating',
               'airconditioning', 'prefarea']
for col in binary_cols:
    df_encoded[col] = df_encoded[col].map({'yes': 1, 'no': 0})
    print(f"    Encoded '{col}': yes->1, no->0")

# Furnishing status - one hot encode
print(f"    One-hot encoding 'furnishingstatus'...")
furnishing_dummies = pd.get_dummies(df_encoded['furnishingstatus'], prefix='furnishing')
df_encoded = pd.concat([df_encoded, furnishing_dummies], axis=1)
df_encoded = df_encoded.drop('furnishingstatus', axis=1)
print(f"    Created columns: {list(furnishing_dummies.columns)}")

# Separate features and target
feature_cols = [col for col in df_encoded.columns if col != target_col]
X = df_encoded[feature_cols].copy()
y = df_encoded[target_col].copy()

print(f"\n    Final features ({len(feature_cols)}): {feature_cols}")

# ============================================================
# STEP 4: Split into train/test sets
# ============================================================
print("\n[4] Splitting into train/test sets (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"    Training set: {X_train.shape[0]} samples")
print(f"    Testing set:  {X_test.shape[0]} samples")

# ============================================================
# STEP 5: Train Linear Regression model
# ============================================================
print("\n[5] Training Linear Regression model...")
model = LinearRegression()
model.fit(X_train, y_train)
print("    Model training complete!")

# ============================================================
# STEP 6: Predict and Evaluate
# ============================================================
print("\n[6] Making predictions & evaluating...")

y_pred = model.predict(X_test)

# Metrics
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
mae = mean_absolute_error(y_test, y_pred)
n = X_test.shape[0]
p = X_test.shape[1]
adj_r2 = 1 - ((1 - r2) * (n - 1) / (n - p - 1))

print(f"\n{'=' * 50}")
print(f"MODEL EVALUATION METRICS")
print(f"{'=' * 50}")
print(f"  R² Score:           {r2:.4f}")
print(f"  Adjusted R² Score:  {adj_r2:.4f}")
print(f"  RMSE:               ${rmse:,.2f}")
print(f"  MAE:                ${mae:,.2f}")
print(f"{'=' * 50}")

print(f"\n  Coefficients (feature impact):")
coef_df = pd.DataFrame({
    'Feature': feature_cols,
    'Coefficient': model.coef_
})
coef_df['Abs_Coeff'] = np.abs(coef_df['Coefficient'])
coef_df = coef_df.sort_values('Abs_Coeff', ascending=False)
for i, row in coef_df.iterrows():
    print(f"    {row['Feature']:25s}: {row['Coefficient']:+12.2f}")

print(f"\n  Intercept: {model.intercept_:,.2f}")

# ============================================================
# STEP 7: Plot Predicted vs Actual
# ============================================================
print("\n[7] Generating Predicted vs Actual plot...")

plt.figure(figsize=(10, 8))

# Scatter plot
plt.scatter(y_test, y_pred, alpha=0.5, color='steelblue', edgecolors='white', linewidth=0.5)

# Perfect prediction line
min_val = min(y_test.min(), y_pred.min())
max_val = max(y_test.max(), y_pred.max())
plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

# Regression line on predictions
z = np.polyfit(y_test, y_pred, 1)
p = np.poly1d(z)
plt.plot(sorted(y_test), p(sorted(y_test)), 'g-', linewidth=2,
         label=f'Regression Line (slope={z[0]:.2f})')

plt.xlabel('Actual Price', fontsize=12)
plt.ylabel('Predicted Price', fontsize=12)
plt.title('House Price Prediction: Predicted vs Actual Values\nLinear Regression Model',
          fontsize=14, fontweight='bold')
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)

# Add R² annotation
plt.annotate(f'R² = {r2:.4f}', xy=(0.05, 0.9), xycoords='axes fraction',
             fontsize=14, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
plt.annotate(f'RMSE = {rmse:,.0f}', xy=(0.05, 0.82), xycoords='axes fraction',
             fontsize=12, bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig('predicted_vs_actual.png', dpi=150)
print("    Plot saved as 'predicted_vs_actual.png'")
plt.close()

# ============================================================
# STEP 8: Show sample predictions
# ============================================================
print("\n[8] Sample Predictions (first 10 test samples):")
print(f"{'Index':>6} {'Actual':>12} {'Predicted':>12} {'Error':>12} {'Error%':>10}")
print("-" * 52)
sample_results = pd.DataFrame({
    'Actual': y_test.values[:10],
    'Predicted': y_pred[:10]
})
sample_results['Error'] = sample_results['Actual'] - sample_results['Predicted']
sample_results['Error%'] = (abs(sample_results['Error']) / sample_results['Actual']) * 100
for idx, row in sample_results.iterrows():
    print(f"{idx:>6} {row['Actual']:>10,.0f} {row['Predicted']:>10,.0f} {row['Error']:>+10,.0f} {row['Error%']:>8.1f}%")

print("\n" + "=" * 70)
print("HOUSE PRICE PREDICTION COMPLETED SUCCESSFULLY!")
print("=" * 70)

