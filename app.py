
import streamlit as st
import pandas as pd
import joblib

model = joblib.load("best_loan_model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

st.title("Loan Approval Prediction App")

Gender = st.selectbox("Gender", ["Male", "Female"])
Married = st.selectbox("Married", ["Yes", "No"])
Dependents = st.selectbox("Dependents", [0, 1, 2, 3])
Education = st.selectbox("Education", ["Graduate", "Not Graduate"])
Self_Employed = st.selectbox("Self Employed", ["Yes", "No"])
ApplicantIncome = st.number_input("Applicant Income", min_value=0)
CoapplicantIncome = st.number_input("Coapplicant Income", min_value=0)
LoanAmount = st.number_input("Loan Amount", min_value=0)
Loan_Amount_Term = st.number_input("Loan Amount Term", min_value=0)
Credit_History = st.selectbox("Credit History", [0.0, 1.0])
Property_Area = st.selectbox("Property Area", ["Urban", "Semiurban", "Rural"])

if st.button("Predict"):
    TotalIncome = ApplicantIncome + CoapplicantIncome
    IncomePerLoan = TotalIncome / (LoanAmount + 1)
    Log_LoanAmount = np.log(LoanAmount + 1)
    Log_TotalIncome = np.log(TotalIncome + 1)

    input_df = pd.DataFrame([{
        "Gender": Gender,
        "Married": Married,
        "Dependents": Dependents,
        "Education": Education,
        "Self_Employed": Self_Employed,
        "ApplicantIncome": ApplicantIncome,
        "CoapplicantIncome": CoapplicantIncome,
        "LoanAmount": LoanAmount,
        "Loan_Amount_Term": Loan_Amount_Term,
        "Credit_History": Credit_History,
        "Property_Area": Property_Area,
        "TotalIncome": TotalIncome,
        "IncomePerLoan": IncomePerLoan,
        "Log_LoanAmount": Log_LoanAmount,
        "Log_TotalIncome": Log_TotalIncome
    }])

    input_processed = preprocessor.transform(input_df)
    if hasattr(input_processed, "toarray"):
        input_processed = input_processed.toarray()

    prediction = model.predict(input_processed)[0]

    if prediction == 1:
        st.success("Loan Approved")
    else:
        st.error("Loan Not Approved")
