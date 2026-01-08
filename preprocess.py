import pandas as pd


def load_data():
    df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
    return df


def handle_missing_values(df):
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"].fillna(df["TotalCharges"].median(), inplace=True)
    return df


def encode_target(df):
    df["Churn"] = df["Churn"].map({"Yes": 1, "No": 0})
    return df


def encode_features(df):
    categorical_cols = df.select_dtypes(include=["object"]).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df


def preprocess_data():
    df = load_data()
    df = handle_missing_values(df)
    df = encode_target(df)
    df = encode_features(df)
    return df
