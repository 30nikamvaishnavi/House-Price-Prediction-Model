# House Price Prediction Model

This project contains two machine learning experiments:

- House price prediction using Linear Regression on the `Housing.csv` dataset
- Titanic survival prediction using Logistic Regression

The scripts generate prediction outputs and plots, including:

- `predicted_vs_actual.png`
- `confusion_matrix.png`
- `roc_curve.png`

## Project Structure

```text
House Price Prediction Model/
├── README.md
├── Housing.csv
├── house_price_prediction.py
├── titanic_logistic_regression.py
├── run_all.py
├── predicted_vs_actual.png
├── confusion_matrix.png
├── roc_curve.png
```

## Features

### House Price Prediction
- Loads and explores the housing dataset
- Encodes categorical values
- Trains a Linear Regression model
- Evaluates with R², Adjusted R², RMSE, and MAE
- Saves a predicted-vs-actual visualization

### Titanic Survival Prediction
- Loads a cleaned Titanic dataset
- Selects relevant features
- Trains a Logistic Regression model
- Evaluates accuracy, precision, recall, F1-score, and ROC-AUC
- Saves confusion matrix and ROC curve plots

## Requirements

Install the required Python dependencies:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

## How to Run

From the project folder:

```bash
python run_all.py
```

This executes both models sequentially.

You can also run each script individually:

```bash
python house_price_prediction.py
python titanic_logistic_regression.py
```

## Important Note for Titanic Script

The Titanic script currently references a local absolute dataset path:

```python
pd.read_csv("c:/Projects/Titanic_Data_Cleaning/Titanic_Cleaned.csv")
```

If you clone this project to another machine or a different folder, update that path to the location of your Titanic cleaned CSV file, or place the CSV in the project folder and use a relative path.

## Output

After running the scripts, the project will generate visual evaluation plots for model performance.

## License

This project is for educational and demonstration purposes.
