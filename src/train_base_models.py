from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import os


def train_base_models(X_train, y_train, X_val, y_val):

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
        # 2. Define models
        # ----------------------------
        models = {
            "logistic": LogisticRegression(max_iter=1000, random_state=42),
            "tree": DecisionTreeClassifier(random_state=42),
            "rf": RandomForestClassifier(n_estimators=100, random_state=42)
        }

        trained_models = {}
        scores = {}

        # ----------------------------
        # 3. Training loop
        # ----------------------------
        for name, model in models.items():

            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_val)

                acc = accuracy_score(y_val, preds)

                trained_models[name] = model
                scores[name] = acc

                # Save model
                joblib.dump(model, f"models/{name}.pkl")

                print(f"{name} trained successfully. Validation Accuracy: {acc}")

            except Exception as e:
                print(f"Error training {name}: {str(e)}")

        return trained_models, scores

    except Exception as e:
        print(f"Error in train_base_models: {str(e)}")
        return {}, {}