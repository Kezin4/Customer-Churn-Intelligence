
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal


# Step 1: Locate the project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Step 2: Load the trained model and threshold
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "models" / "threshold.pkl"

model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)


# Step 3: Create the FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predicts customer churn using a trained Random Forest model",
    version="1.0"
)


# Step 4: Define the customer input structure
class CustomerData(BaseModel):

    gender: Literal["Female", "Male"]
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: Literal["Yes", "No"]
    Dependents: Literal["Yes", "No"]
    tenure: int = Field(ge=0, le=72)

    PhoneService: Literal["Yes", "No"]
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]

    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]

    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: Literal["Yes", "No"]

    PaymentMethod: Literal[
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)"
    ]

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# Step 5: Create a welcome endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Step 6: Create the prediction endpoint
@app.post("/predict")
def predict_churn(customer: CustomerData):

    # Convert customer details into a DataFrame
    input_data = pd.DataFrame([customer.model_dump()])

    # Get the probability of churn (Yes)
    yes_index = list(model.classes_).index("Yes")
    churn_probability = model.predict_proba(input_data)[0, yes_index]

    # Apply the selected threshold
    prediction = (
        "Yes" if churn_probability >= threshold else "No"
    )

    # Generate a basic retention recommendation
    if prediction == "Yes":
        recommendation = (
            "Consider a customer retention offer."
        )
    else:
        recommendation = (
            "Continue regular customer engagement."
        )

    return {
        "churn_prediction": prediction,
        "churn_probability": round(float(churn_probability), 4),
        "classification_threshold": threshold,
        "retention_recommendation": recommendation
    }
