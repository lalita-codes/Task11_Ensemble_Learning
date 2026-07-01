from xgboost import XGBClassifier
import joblib
import os
from sklearn.metrics import accuracy_score


def train_xgboost(X_train, y_train, X_val, y_val):

    try:
        # ----------------------------
        # 1. Input validation
        # ----------------------------
        if X_train is None or y_train is None:
            raise ValueError("Training data is None")

        if X_val is None or y_val is None:
            raise ValueError("Validation data is None")

        if len(X_train) == 0 or len(X_val) == 0:
            raise ValueError("Empty training or validation data")

        # Ensure models folder exists
        os.makedirs("models", exist_ok=True)

        # ----------------------------
        # 2. Define model
        # ----------------------------
        model = XGBClassifier(
            n_estimators=120,       # number of trees
            max_depth=4,            # controls overfitting
            learning_rate=0.1,      # contribution of each tree
            subsample=0.8,          # row sampling
            colsample_bytree=0.8,   # feature sampling
            eval_metric="logloss",  # evaluation metric
            random_state=42
        )

        # ----------------------------
        # 3. Train model
        # ----------------------------
        model.fit(X_train, y_train)

        # ----------------------------
        # 4. Validation prediction
        # ----------------------------
        preds = model.predict(X_val)
        acc = accuracy_score(y_val, preds)

        # ----------------------------
        # 5. Save model
        # ----------------------------
        joblib.dump(model, "models/xgboost_model.pkl")

        print("\nXGBoost trained successfully.")
        print("Validation Accuracy:", acc)

        return model, acc

    except Exception as e:
        print(f"Error in train_xgboost: {str(e)}")
        return None, 0.0