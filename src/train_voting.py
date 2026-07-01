from sklearn.ensemble import VotingClassifier
import joblib
import os


def train_voting(models, X_train, y_train):

    try:
        # ----------------------------
        # 1. Validate inputs
        # ----------------------------
        if models is None or len(models) == 0:
            raise ValueError("Base models are missing")

        if X_train is None or y_train is None:
            raise ValueError("Training data is None")

        # Ensure required models exist
        required = ["logistic", "tree", "rf"]
        for r in required:
            if r not in models:
                raise ValueError(f"Missing model: {r}")

        # Ensure models folder exists
        os.makedirs("models", exist_ok=True)

        # ----------------------------
        # 2. Define Voting Classifier
        # ----------------------------
        voting = VotingClassifier(
            estimators=[
                ("lr", models["logistic"]),
                ("dt", models["tree"]),
                ("rf", models["rf"])
            ],
            voting="hard"
        )

        # ----------------------------
        # 3. Train model
        # ----------------------------
        voting.fit(X_train, y_train)

        # ----------------------------
        # 4. Save model
        # ----------------------------
        joblib.dump(voting, "models/voting_classifier.pkl")

        print("Voting model trained successfully.")

        return voting

    except Exception as e:
        print(f"Error in train_voting: {str(e)}")
        return None