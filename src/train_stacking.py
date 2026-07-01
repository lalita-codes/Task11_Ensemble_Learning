from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
import joblib
import os


def train_stacking(models, X_train, y_train):

    try:
        # ----------------------------
        # 1. Validate inputs
        # ----------------------------
        if models is None or len(models) == 0:
            raise ValueError("Base models are missing or empty")

        if X_train is None or y_train is None:
            raise ValueError("Training data is None")

        # Ensure required models exist
        required = ["logistic", "tree", "rf"]
        for r in required:
            if r not in models:
                raise ValueError(f"Missing base model: {r}")

        # Ensure models folder exists
        os.makedirs("models", exist_ok=True)

        # ----------------------------
        # 2. Define stacking estimators
        # ----------------------------
        estimators = [
            ("lr", models["logistic"]),
            ("dt", models["tree"]),
            ("rf", models["rf"])
        ]

        # ----------------------------
        # 3. Create stacking model
        # ----------------------------
        stack = StackingClassifier(
            estimators=estimators,
            final_estimator=LogisticRegression(),
            cv=5
        )

        # ----------------------------
        # 4. Train model
        # ----------------------------
        stack.fit(X_train, y_train)

        # ----------------------------
        # 5. Save model
        # ----------------------------
        joblib.dump(stack, "models/stacking_classifier.pkl")

        print("Stacking model trained successfully.")

        return stack

    except Exception as e:
        print(f"Error in train_stacking: {str(e)}")
        return None