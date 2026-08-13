"""
Titanic Survival Prediction — Logistic Regression
===================================================
- Train Logistic Regression on Titanic dataset
- Predict survival
- Evaluate accuracy, precision, recall, F1-score
- Plot confusion matrix
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve
)

print("=" * 70)
print("TITANIC SURVIVAL PREDICTION — LOGISTIC REGRESSION")
print("=" * 70)

# ============================================================
# STEP 1: Load cleaned dataset
# ============================================================
print("\n[1] Loading cleaned Titanic dataset...")
df = pd.read_csv("c:/Projects/Titanic_Data_Cleaning/Titanic_Cleaned.csv")
print(f"    Dataset loaded! Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"    Columns: {list(df.columns)}")

# ============================================================
# STEP 2: Feature selection
# ============================================================
print("\n[2] Selecting features for logistic regression...")

# Define feature columns and target
feature_cols = ['Pclass', 'Age', 'SibSp', 'Parch', 'Fare', 
                'Sex_Encoded', 'Embarked_C', 'Embarked_Q', 'Embarked_S']

# Verify all columns exist
available_cols = [col for col in feature_cols if col in df.columns]
missing_cols = [col for col in feature_cols if col not in df.columns]
if missing_cols:
    print(f"    WARNING: Missing columns: {missing_cols}")
    
X = df[available_cols].copy()
y = df['Survived'].copy()

print(f"    Features ({len(available_cols)}): {available_cols}")
print(f"    Target: Survived")
print(f"    Class distribution:\n{df['Survived'].value_counts().to_string()}")
print(f"    Survival rate: {df['Survived'].mean():.2%}")

# ============================================================
# STEP 3: Split into train/test sets
# ============================================================
print("\n[3] Splitting into train/test sets (80/20)...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Training set:   {X_train.shape[0]} samples")
print(f"    Testing set:    {X_test.shape[0]} samples")

# ============================================================
# STEP 4: Feature Scaling
# ============================================================
print("\n[4] Applying StandardScaler...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
print("    Scaling complete!")

# ============================================================
# STEP 5: Train Logistic Regression model
# ============================================================
print("\n[5] Training Logistic Regression model...")
logreg = LogisticRegression(random_state=42, max_iter=1000, C=1.0, solver='lbfgs')
logreg.fit(X_train_scaled, y_train)
print("    Model training complete!")

# ============================================================
# STEP 6: Predict and Evaluate
# ============================================================
print("\n[6] Making predictions & evaluating...")

y_pred = logreg.predict(X_test_scaled)
y_pred_proba = logreg.predict_proba(X_test_scaled)[:, 1]

# Metrics
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
auc_roc = roc_auc_score(y_test, y_pred_proba)

print(f"\n{'=' * 50}")
print(f"MODEL EVALUATION METRICS")
print(f"{'=' * 50}")
print(f"  Accuracy:   {accuracy:.4f} ({accuracy*100:.2f}%)")
print(f"  Precision:  {precision:.4f} ({precision*100:.2f}%)")
print(f"  Recall:     {recall:.4f} ({recall*100:.2f}%)")
print(f"  F1-Score:   {f1:.4f} ({f1*100:.2f}%)")
print(f"  AUC-ROC:    {auc_roc:.4f} ({auc_roc*100:.2f}%)")
print(f"{'=' * 50}")

print(f"\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=['Not Survived', 'Survived']))

# Display feature importance (coefficients)
print(f"\n  Feature Importance (absolute coefficient value):")
feature_importance = pd.DataFrame({
    'Feature': available_cols,
    'Coefficient': logreg.coef_[0]
})
feature_importance['Abs_Coefficient'] = np.abs(feature_importance['Coefficient'])
feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)
for i, row in feature_importance.iterrows():
    direction = "Increases survival" if row['Coefficient'] > 0 else "Decreases survival"
    print(f"    {row['Feature']:20s}: {row['Coefficient']:+7.4f}  ({direction})")

# ============================================================
# STEP 7: Confusion Matrix
# ============================================================
print("\n[7] Generating Confusion Matrix plot...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
            xticklabels=['Not Survived', 'Survived'],
            yticklabels=['Not Survived', 'Survived'])
plt.xlabel('Predicted Label', fontsize=12)
plt.ylabel('True Label', fontsize=12)
plt.title('Titanic Survival Prediction — Confusion Matrix\nLogistic Regression', 
          fontsize=14, fontweight='bold')

# Add annotations with metrics
plt.annotate(f'Accuracy: {accuracy:.2%}\nPrecision: {precision:.2%}\nRecall: {recall:.2%}\nF1: {f1:.2%}', 
             xy=(1.3, 0.5), xycoords='axes fraction', fontsize=11,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
print("    Confusion Matrix saved as 'confusion_matrix.png'")
plt.close()

# ============================================================
# STEP 8: ROC Curve
# ============================================================
print("[8] Generating ROC Curve plot...")

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC Curve (AUC = {auc_roc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random Classifier')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (1 - Specificity)', fontsize=12)
plt.ylabel('True Positive Rate (Sensitivity)', fontsize=12)
plt.title('Titanic Survival Prediction — ROC Curve\nLogistic Regression', 
          fontsize=14, fontweight='bold')
plt.legend(loc='lower right', fontsize=11)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=150)
print("    ROC Curve saved as 'roc_curve.png'")
plt.close()

# ============================================================
# STEP 9: Show sample predictions
# ============================================================
print("\n[9] Sample Predictions (first 15 test samples):")
print(f"{'Index':>6} {'Actual':>8} {'Predicted':>10} {'Prob.':>8} {'Correct?':>10}")
print("-" * 44)
for idx in range(min(15, len(y_test))):
    actual = y_test.values[idx]
    pred = y_pred[idx]
    prob = y_pred_proba[idx]
    correct = "✓" if actual == pred else "✗"
    print(f"{idx:>6} {actual:>8} {pred:>10} {prob:>7.2%} {correct:>10}")

print("\n" + "=" * 70)
print("TITANIC LOGISTIC REGRESSION COMPLETED SUCCESSFULLY!")
print("=" * 70)

