import pandas as pd
import os


def load_data(path):
    try:
        # Check if file exists
        if not os.path.exists(path):
            raise FileNotFoundError(f"File not found at path: {path}")

        # Try reading dataset
        df = pd.read_csv(path)

        # Basic validation
        if df.empty:
            raise ValueError("Dataset is empty")

        print(f"Dataset loaded successfully with shape: {df.shape}")

        return df

    except FileNotFoundError as e:
        print(f"File Error: {str(e)}")
        return None

    except pd.errors.EmptyDataError:
        print("Error: CSV file is empty or corrupted")
        return None

    except pd.errors.ParserError:
        print("Error: CSV parsing failed. Check file format")
        return None

    except Exception as e:
        print(f"Unexpected error while loading data: {str(e)}")
        return None