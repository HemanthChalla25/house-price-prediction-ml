# 🏠 House Price Prediction: Machine Learning from Scratch to Production

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3%2B-orange)
![License](https://img.shields.io/badge/license-MIT-green)

An end-to-end machine learning pipeline that predicts California house prices. It implements **linear regression from scratch with NumPy** (gradient descent, hand-derived gradients) and benchmarks it against **scikit-learn, Random Forest and XGBoost**, with leakage-safe preprocessing, cross-validation, unit tests and reproducible experiments.

> **Why this project?** Calling `model.fit()` is easy. This repo shows I understand what happens *inside* the model: the loss function, the gradients, the training loop, and how to evaluate results honestly.

---

## ✨ Highlights

- **Linear regression built from scratch** using only NumPy, verified against scikit-learn with unit tests
- **4 to 5 models compared** on the same data: from-scratch linear, sklearn linear, Ridge, Random Forest, XGBoost
- **No data leakage:** scalers are fitted on training data only, and inside each cross-validation fold
- **Honest model selection:** the best model is chosen by cross-validation on the training set, never by peeking at the test set
- **Reproducible:** fixed random seed and centralized `config.py`
- **Auto-generated results:** metrics, plots and this README's results table are produced by one command

---

## 📊 Results

<!-- RESULTS_START -->

_Run `python -m src.train` to generate and populate this section._

<!-- RESULTS_END -->

---

## 🗂️ Project Structure

```
house-price-prediction-ml/
├── README.md
├── requirements.txt
├── config.py                  # paths, seed, hyperparameters
├── pytest.ini
├── data/                      # dataset notes (data loads via scikit-learn)
├── notebooks/
│   └── 01_eda.ipynb           # exploratory data analysis
├── src/
│   ├── data_loader.py         # load + train/test split
│   ├── preprocessing.py       # feature engineering + scaling
│   ├── linear_regression.py   # from-scratch gradient descent model
│   ├── models.py              # Ridge, Random Forest, XGBoost
│   ├── evaluate.py            # metrics and plots
│   └── train.py               # runs the full pipeline
├── tests/
│   └── test_linear_regression.py
├── results/                   # metrics table and plots
└── models/                    # saved best model
```

---

## 🚀 Getting Started

```bash
# 1. Clone the repository
git clone https://github.com/<HemanthChalla25>/house-price-prediction-ml.git
cd house-price-prediction-ml

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the full pipeline (trains all models, saves results)
python -m src.train

# 4. Run the unit tests
pytest
```

Use the saved model:

```python
import joblib

bundle = joblib.load("models/best_model.joblib")
model, features = bundle["model"], bundle["features"]
# model.predict(new_data[features])
```

---

## 🧠 Methodology

**Dataset:** California Housing (1990 US Census), 20,640 block groups, 8 original features. Target is the median house value in units of $100,000.

**Feature engineering:** two ratio features, `BedroomRatio` (bedrooms / rooms) and `RoomsPerPerson` (rooms / occupants).

**Models**

| Model | Idea |
|---|---|
| Linear Regression (from scratch) | Minimize MSE with batch gradient descent, gradients derived by hand |
| Linear Regression (sklearn) | Reference implementation to validate the scratch version |
| Ridge Regression | Linear model with an L2 penalty to reduce overfitting |
| Random Forest | Many decision trees averaged together (bagging) |
| XGBoost | Trees trained sequentially, each correcting the last (boosting) |

**Evaluation:** RMSE, MAE and R2 on a held-out 20% test set, plus 5-fold cross-validation on the training set.

**The maths behind the from-scratch model**

```
prediction:   y_hat = X·w + b
loss (MSE):   L = (1/n) Σ (y_hat - y)²
gradients:    dL/dw = (2/n) Xᵀ (y_hat - y)      dL/db = (2/n) Σ (y_hat - y)
update:       w ← w - lr · dL/dw                b ← b - lr · dL/db
```

---

## 🔍 Key Learnings

- **Data leakage is subtle.** Scaling before splitting, or before cross-validation, quietly inflates scores. Pipelines fix this.
- **Linear models have a ceiling** on this data because location effects are non-linear, which is why tree-based models can outperform them.
- **The dataset caps prices at $500,000**, so no model can learn the true value of the most expensive homes.
- **Select models on validation data, report on test data.** The test set is touched only once, at the end.

---

## 🛣️ Future Improvements

- Hyperparameter tuning with `RandomizedSearchCV` or Optuna
- Model explainability with SHAP values
- Serve the model through a FastAPI endpoint with Docker
- Geographic features (distance to coast, clustering of locations)

---

## 📄 License

Released under the [MIT License](LICENSE).
