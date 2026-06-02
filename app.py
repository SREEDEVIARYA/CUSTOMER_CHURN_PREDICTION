from flask import Flask, render_template, request
import pandas as pd
import joblib
import mysql.connector
from datetime import datetime

app = Flask(__name__)

# Load saved model + scaler + columns
model = joblib.load("model/churn_model.pkl")
scaler = joblib.load("model/scaler.pkl")
columns = joblib.load("model/columns.pkl")


# -------------------------------
# MySQL Connection Function
# -------------------------------
def get_db_connection():
    conn = mysql.connector.connect(
        host="localhost",
        user="root",
        password="ARYASREE@2020",   # change this
        database="churn_db"
    )
    return conn


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict_page")
def predict_page():
    return render_template("predict.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Get user inputs
        gender = request.form["gender"]
        SeniorCitizen = int(request.form["SeniorCitizen"])
        Partner = request.form["Partner"]
        Dependents = request.form["Dependents"]
        tenure = int(request.form["tenure"])
        PhoneService = request.form["PhoneService"]
        InternetService = request.form["InternetService"]
        Contract = request.form["Contract"]
        MonthlyCharges = float(request.form["MonthlyCharges"])
        TotalCharges = float(request.form["TotalCharges"])

        # Create input dataframe
        input_data = {
            "SeniorCitizen": SeniorCitizen,
            "tenure": tenure,
            "MonthlyCharges": MonthlyCharges,
            "TotalCharges": TotalCharges,
            "gender": gender,
            "Partner": Partner,
            "Dependents": Dependents,
            "PhoneService": PhoneService,
            "InternetService": InternetService,
            "Contract": Contract
        }

        df_input = pd.DataFrame([input_data])

        # Encode categorical
        df_input_encoded = pd.get_dummies(df_input)

        # Add missing columns
        for col in columns:
            if col not in df_input_encoded.columns:
                df_input_encoded[col] = 0

        # Ensure correct order
        df_input_encoded = df_input_encoded[columns]

        # Scale input
        scaled_input = scaler.transform(df_input_encoded)

        # Predict
        prediction = model.predict(scaled_input)[0]
        prob = model.predict_proba(scaled_input)[0][1]

        if prediction == 1:
            result = "CHURN"
        else:
            result = "NOT CHURN"

        probability_percent = round(prob * 100, 2)

        # -------------------------------
        # Insert into MySQL Database
        # -------------------------------
        conn = get_db_connection()
        cursor = conn.cursor()

        sql = """
        INSERT INTO churn_predictions
        (gender, senior_citizen, partner, dependents, tenure,
         phone_service, internet_service, contract,
         monthly_charges, total_charges, prediction, probability, predicted_at)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """

        values = (
            gender, SeniorCitizen, Partner, Dependents, tenure,
            PhoneService, InternetService, Contract,
            MonthlyCharges, TotalCharges,
            result, probability_percent,
            datetime.now()
        )

        cursor.execute(sql, values)
        conn.commit()

        cursor.close()
        conn.close()

        # Return result page
        return render_template("result.html",
                               prediction=result,
                               probability=probability_percent)

    except Exception as e:
        return f"Error Occurred: {e}"


if __name__ == "__main__":
    app.run(debug=True)