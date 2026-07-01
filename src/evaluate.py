from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_curve,
    auc
)

import matplotlib.pyplot as plt
import seaborn as sns
import os


def evaluate_model(model, X_test, y_test, name):

    try:
        preds = model.predict(X_test)

        acc = accuracy_score(y_test, preds)
        report = classification_report(y_test, preds)

        print("\n==============================")
        print(name)
        print("Accuracy:", acc)
        print(report)

        # Ensure output folder exists
        os.makedirs("outputs", exist_ok=True)

        # ----------------------------
        # 1. Save Classification Report
        # ----------------------------
        report_path = f"outputs/{name}_classification_report.txt"
        with open(report_path, "w") as f:
            f.write(f"Model: {name}\n")
            f.write("\nClassification Report:\n")
            f.write(report)

        # ----------------------------
        # 2. Confusion Matrix
        # ----------------------------
        cm = confusion_matrix(y_test, preds)

        plt.figure()
        sns.heatmap(cm, annot=True, fmt="d")
        plt.title(f"{name} Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("Actual")

        cm_path = f"outputs/{name}_confusion_matrix.png"
        plt.savefig(cm_path)
        plt.close()

        # ----------------------------
        # 3. ROC Curve (FIXED)
        # ----------------------------
        try:
            if hasattr(model, "predict_proba"):
                y_prob = model.predict_proba(X_test)[:, 1]

                fpr, tpr, _ = roc_curve(y_test, y_prob)
                roc_auc = auc(fpr, tpr)

                plt.figure()
                plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
                plt.plot([0, 1], [0, 1], linestyle="--")

                plt.xlabel("False Positive Rate")
                plt.ylabel("True Positive Rate")
                plt.title(f"{name} ROC Curve")
                plt.legend()

                roc_path = f"outputs/{name}_roc_curve.png"
                plt.savefig(roc_path)
                plt.close()

        except Exception as e:
            print(f"ROC error for {name}: {str(e)}")

        return acc, report

    except Exception as e:
        print(f"Error while evaluating {name}: {str(e)}")
        return None, None