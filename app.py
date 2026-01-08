from fastapi import FastAPI
import joblib
import pandas as pd

from preprocess import preprocess_data

app = FastAPI(title="Customer Churn Prediction API")

# Load trained model
model = joblib.load("model/churn_model.pkl")


@app.post("/predict")
def predict(data: dict):
    # Get training feature structure
    df_full = preprocess_data()
    feature_columns = df_full.drop("Churn", axis=1).columns

    # Create input dataframe
    input_df = pd.DataFrame([data])

    # Align input with training columns
    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    prediction = model.predict(input_df)[0]
    result = "Churn" if prediction == 1 else "No Churn"

    return {"prediction": result}
