📊 Customer Churn Prediction – AI ML API

🔍 Project Overview

Customer churn is a major challenge for subscription-based businesses.
This project builds an end-to-end AI solution that predicts whether a customer is likely to churn (leave) or stay, based on their service usage and account details.

The solution covers:

Data preprocessing

Machine learning model training

Model evaluation

Model deployment using FastAPI

Real-time prediction via REST API

🎯 Problem Statement

Businesses lose revenue when customers leave unexpectedly.
The goal of this project is to predict customer churn in advance, allowing businesses to take preventive actions such as targeted offers or support.

📁 Dataset

Dataset: Telco Customer Churn Dataset
Dataset Source:
The dataset used in this project is the **Telco Customer Churn Dataset**, originally published by IBM and publicly available on Kaggle.  
It is commonly used for customer churn analysis and machine learning practice.


Target Column: Churn (Yes / No)

Rows: 7043

Features include:

Customer demographics

Subscription details

Services used

Billing and payment information

🧹 Data Preprocessing

The following preprocessing steps were applied:

Handled missing values

Converted TotalCharges from text to numeric

Filled missing values using median imputation

Feature encoding

Target variable (Churn) encoded as:

Yes → 1

No → 0

Categorical features encoded using One-Hot Encoding

Clean preprocessing pipeline

Modular functions created for reusability

Same preprocessing logic reused during training and API inference

🤖 Model Building

Two machine learning models were trained and evaluated:

1️⃣ Logistic Regression

Simple and interpretable baseline model

Achieved ~81% accuracy

2️⃣ Random Forest Classifier

Handles non-linear relationships

Achieved ~80% accuracy

✅ Final Model Selected

Logistic Regression was chosen due to:

Slightly better accuracy

Better interpretability

Faster inference for deployment

📈 Model Evaluation

Models were evaluated using:

Accuracy

Precision

Recall

F1-score

Logistic Regression showed better overall balance between precision and recall, making it suitable for churn prediction.

🚀 API Deployment (FastAPI)

The trained model is deployed using FastAPI to enable real-time predictions.

🔗 Endpoint
POST /predict

📥 Sample Request (JSON)
{
  "tenure": 12,
  "MonthlyCharges": 75,
  "TotalCharges": 900,
  "SeniorCitizen": 0
}

📤 Sample Response
{
  "prediction": "No Churn"
}

🧪 API Testing

Interactive Swagger UI available at:

http://127.0.0.1:8000/docs

🛠️ Project Structure
customer-churn-ai/
│
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
│
├── model/
│   └── churn_model.pkl
│
├── notebooks/
│   └── 01_data_understanding.ipynb
│
├── preprocess.py
├── train_model.py
├── app.py
├── requirements.txt
└── README.md

▶️ How to Run the Project
1️⃣ Install dependencies
pip install -r requirements.txt

2️⃣ Train the model
python train_model.py

3️⃣ Run the API
uvicorn app:app --reload

4️⃣ Open API Docs
http://127.0.0.1:8000/docs

🔮 Future Improvements

Feature scaling to improve model convergence

Hyperparameter tuning

Adding probability scores to predictions

Automating full preprocessing inside the API

Deploying the API on cloud platforms (AWS / Azure)

🧠 Key Learnings

Built a complete ML pipeline from data preprocessing to deployment

Understood real-world data issues and model behavior

Implemented reusable preprocessing for both training and inference

Gained hands-on experience in deploying ML models as APIs

👤 Author

Amal VP
AI / ML Developer 
