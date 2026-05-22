from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("models/loan_model.pkl")


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():

    gender = int(request.form['gender'])
    married = int(request.form['married'])
    dependents = int(request.form['dependents'])
    education = int(request.form['education'])
    self_employed = int(request.form['self_employed'])
    applicant_income = float(request.form['applicant_income'])
    coapplicant_income = float(request.form['coapplicant_income'])
    loan_amount = float(request.form['loan_amount'])
    loan_term = float(request.form['loan_term'])
    credit_history = float(request.form['credit_history'])
    property_area = int(request.form['property_area'])

    features = np.array([[
        gender,
        married,
        dependents,
        education,
        self_employed,
        applicant_income,
        coapplicant_income,
        loan_amount,
        loan_term,
        credit_history,
        property_area
    ]])

    prediction = model.predict(features)

    probability = model.predict_proba(features)[0][1]

    approval_percentage = round(probability * 100, 2)

    if probability >= 0.75:
        risk_level = "Low Risk 🟢"
    elif probability >= 0.50:
        risk_level = "Medium Risk 🟡"
    else:
        risk_level = "High Risk 🔴"
    if prediction[0] == 1:
        result = "Loan Approved ✅"

        recommendation = """
        Customer profile indicates healthy repayment capability.
        Maintaining strong credit behavior and stable income can further improve future loan opportunities.
        """

    else:
        result = "Loan Rejected ❌"

        recommendation = """
        Loan risk appears higher due to weaker financial indicators.
        Improving credit history, reducing loan burden, and increasing income stability may improve approval chances.
        """

    return render_template(
        'result.html',
        prediction=result,
        probability=approval_percentage,
        risk=risk_level,
        recommendation=recommendation
    )


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5001)