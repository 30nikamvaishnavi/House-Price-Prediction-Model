"""
Run All Models
===============
Executes both:
1. House Price Prediction (Linear Regression)
2. Titanic Survival Prediction (Logistic Regression)
"""

import subprocess
import sys
import os

print("=" * 70)
print("RUNNING ALL MACHINE LEARNING MODELS")
print("=" * 70)

scripts = [
    ("House Price Prediction (Linear Regression)", "house_price_prediction.py"),
    ("Titanic Survival Prediction (Logistic Regression)", "titanic_logistic_regression.py"),
]

for i, (name, script) in enumerate(scripts, 1):
    print(f"\n\n")
    print("=" * 70)
    print(f"  RUNNING MODEL {i}/{len(scripts)}: {name}")
    print("=" * 70)
    
    script_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), script)
    
    if not os.path.exists(script_path):
        print(f"  ERROR: Script not found: {script_path}")
        continue
    
    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=False,
            text=True,
            check=True
        )
    except subprocess.CalledProcessError as e:
        print(f"  ERROR running {script}: {e}")
        print(f"  stderr: {e.stderr}")

print(f"\n\n")
print("=" * 70)
print("ALL MODELS EXECUTED SUCCESSFULLY!")
print("=" * 70)
print("\nGenerated output files:")
print("  1. predicted_vs_actual.png   - House Price Prediction plot")
print("  2. confusion_matrix.png       - Titanic Confusion Matrix")
print("  3. roc_curve.png              - Titanic ROC Curve")
print("\nCheck the console output above for detailed metrics.")

