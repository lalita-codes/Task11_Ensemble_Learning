from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd


def preprocess_data(df, target_col):

    try:
        # ----------------------------
        # 1. Validate input
        # ----------------------------
        if df is None:
            raise ValueError("Input DataFrame is None")

        if df.empty:
            raise ValueError("Input DataFrame is empty")

        if target_col not in df.columns:
            raise ValueError(f"Target column '{target_col}' not found in dataset")

        # ----------------------------
        # 2. Split features & target
        # ----------------------------
        X = df.drop(columns=[target_col])
        y = df[target_col]

        # ----------------------------
        # 3. Train / Temp split
        # ----------------------------
        X_train, X_temp, y_train, y_temp = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=42,
            stratify=y
        )

        # ----------------------------
        # 4. Validation / Test split
        # ----------------------------
        X_val, X_test, y_val, y_test = train_test_split(
            X_temp,
            y_temp,
            test_size=0.5,
            random_state=42,
            stratify=y_temp
        )

        # ----------------------------
        # 5. Scaling
        # ----------------------------
        scaler = StandardScaler()

        X_train = scaler.fit_transform(X_train)
        X_val = scaler.transform(X_val)
        X_test = scaler.transform(X_test)

        print("Data preprocessing completed successfully.")
        print(f"Train shape: {X_train.shape}")
        print(f"Validation shape: {X_val.shape}")
        print(f"Test shape: {X_test.shape}")

        return X_train, X_val, X_test, y_train, y_val, y_test, scaler

    except Exception as e:
        print(f"Error in preprocessing: {str(e)}")
        return None, None, None, None, None, None, None