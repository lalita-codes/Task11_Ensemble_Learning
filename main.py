from src.data_loader import load_data
from src.preprocess import preprocess_data
from src.train_base_models import train_base_models
from src.train_voting import train_voting
from src.train_stacking import train_stacking
from src.train_xgboost import train_xgboost
from src.evaluate import evaluate_model
from src.utils import save_comparison, save_log

import os
import numpy as np
import random

# -------------------------
# GLOBAL SEED 
# -------------------------
SEED = 42
np.random.seed(SEED)
random.seed(SEED)


def main():

    try:
        # -------------------------
        # Setup
        # -------------------------
        os.makedirs("models", exist_ok=True)
        os.makedirs("outputs", exist_ok=True)

        print("\n[1] Loading dataset...")
        df = load_data("data/heart.csv")

        print("\n[2] Preprocessing data...")
        X_train, X_val, X_test, y_train, y_val, y_test, scaler = preprocess_data(
            df, "target"
        )

        print("\n[3] Training base models...")
        models, base_scores = train_base_models(X_train, y_train, X_val, y_val)

        print("\n[4] Training ensemble models...")
        voting = train_voting(models, X_train, y_train)
        stacking = train_stacking(models, X_train, y_train)

        print("\n[5] Training XGBoost...")
        xgb_model, xgb_acc = train_xgboost(X_train, y_train, X_val, y_val)

        print("\n[6] Evaluating models...")

        results = []

        model_dict = {
            "Logistic": models.get("logistic"),
            "Decision Tree": models.get("tree"),
            "Random Forest": models.get("rf"),
            "XGBoost": xgb_model,
            "Voting": voting,
            "Stacking": stacking
        }

        for name, model in model_dict.items():

            try:
                if model is None:
                    print(f"Skipping {name} (model is None)")
                    continue

                acc, report = evaluate_model(model, X_test, y_test, name)

                if acc is not None:
                    results.append({
                        "model": name,
                        "accuracy": round(acc, 4)
                    })

            except Exception as e:
                print(f"Error evaluating {name}: {str(e)}")

        print("\n[7] Saving outputs...")

        save_comparison(results)

        save_log({
            "seed": SEED,
            "base_validation_scores": base_scores,
            "xgboost_validation_accuracy": round(float(xgb_acc), 4),
            "test_results": results
        })

        print("\nPipeline completed successfully!")

    except FileNotFoundError as e:
        print(f"[ERROR] Dataset file not found: {str(e)}")

    except Exception as e:
        print(f"[ERROR] Unexpected error occurred: {str(e)}")


if __name__ == "__main__":
    main()