## Task 11 – Ensemble Learning

# Project Overview

This project demonstrates Ensemble Learning techniques for heart disease prediction using a structured machine learning pipeline. The goal is to compare individual models with ensemble methods and analyze performance improvements.

---

# Objectives

- Train diverse machine learning models
- Implement ensemble learning techniques
- Compare individual vs ensemble models
- Evaluate using classification metrics
- Ensure reproducibility of results

---

# Dataset

- Dataset: Heart Disease Dataset (Kaggle)
- Target Variable: target
- Problem Type: Binary Classification

---

# Models Implemented

Base Models (Individual Learners)

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

---

Ensemble Learning Methods

🟢 Bagging

- Random Forest Classifier

🔵 Boosting

- XGBoost Classifier

🟣 Voting Ensemble

- Voting Classifier (Hard Voting)

🟠 Stacking Ensemble

- Stacking Classifier

---

# Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib

---

# Project Structure

Task11_Ensemble_Learning/
│
├── data/
│   └── heart.csv
│
├── src/
│   ├── data_loader.py
│   ├── preprocess.py
│   ├── train_base_models.py
│   ├── train_voting.py
│   ├── train_stacking.py
│   ├── train_xgboost.py
│   ├── evaluate.py
│   └── utils.py
│
├──notebook/
│   └── Task11_EDA.ipynb
│
├── models/
│   ├── logistic.pkl
│   ├── tree.pkl
│   ├── rf.pkl
│   ├── xgboost_model.pkl
│   ├── voting_classifier.pkl
│   └── stacking_classifier.pkl
│
├── outputs/
│   ├── experiment_log.txt
│   ├── model_comparison.csv
│   ├── confusion_matrix.png
│   ├── classification_report.txt
│   └── roc_curve.png
│
├── main.py
├── requirements.txt
├── README.md
└── .gitignore

---

#  Installation

pip install -r requirements.txt

---

Run Project

python main.py

---

# Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix

---

# Key Observations

- Ensemble models outperform single models
- Random Forest reduces variance through bagging
- XGBoost improves performance through boosting
- Voting and Stacking improve stability and accuracy
- Logistic Regression performs lowest due to linear limitation

---

# Task Requirements Covered

✔ Base models trained
✔ Bagging implemented (Random Forest)
✔ Boosting implemented (XGBoost)
✔ Voting ensemble implemented
✔ Stacking ensemble implemented
✔ Model comparison completed
✔ Outputs saved
✔ Reproducible pipeline

---

#  Future Improvements

- Hyperparameter tuning
- Cross-validation
- Feature importance analysis
- Model deployment using Flask/FastAPI

---

# Execution Proof

A full screen recording is included showing:

- Data loading
- Preprocessing
- Model training
- Ensemble execution
- Final evaluation
