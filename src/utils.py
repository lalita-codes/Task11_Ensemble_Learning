import pandas as pd
import os


def save_comparison(results, path="outputs/model_comparison.csv"):

    try:
        # Validate input
        if results is None or len(results) == 0:
            raise ValueError("Results list is empty or None")

        # Ensure folder exists
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Convert to DataFrame
        df = pd.DataFrame(results)

        # Save CSV
        df.to_csv(path, index=False)

        print(f"Model comparison saved at {path}")

    except Exception as e:
        print(f"Error saving model comparison: {str(e)}")


def save_log(data, path="outputs/experiment_log.txt"):

    try:
        # Validate input
        if data is None:
            raise ValueError("Log data is None")

        # Ensure folder exists
        os.makedirs(os.path.dirname(path), exist_ok=True)

        # Save log safely
        with open(path, "w") as f:
            f.write(str(data))

        print(f"Experiment log saved at {path}")

    except Exception as e:
        print(f"Error saving log file: {str(e)}")