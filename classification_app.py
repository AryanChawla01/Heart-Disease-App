import json
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
base_dir=Path(__file__).resolve().parent
model_path=base_dir/"classification_model.joblib"
metrics_path=base_dir/"metrics.json"
sex={"Female":0,"Male":1}
chest_pain={"Typical angina":1,"Atypical angina":2,"Non-anginal pain":3,"Asymptomatic (no chest pain)":4}
yes_no={"No":0,"Yes":1}
resting_ecg={"Normal":0,"ST-T wave abnormality":1,"Left ventricular hypertrophy":2}
slope={"Upsloping":1,"Flat":2,"Downsloping":3}
vessels={"0 vessels":0,"1 vessel":1,"2 vessels":2,"3 vessels":3}
thal={"Normal":3,"Fixed defect":6,"Reversible defect":7}
help={"age":"Age in years.","sex":"Sex as recorded in the original data.","trestbps":"Resting blood pressure (the top number) when the patient was admitted.","chol":"Total cholesterol from a blood test.","fbs":"Was fasting blood sugar above 120 mg/dL?","cp":"Type of chest pain reported. In this dataset, people with no chest pain symptoms had the highest rate of disease.","thalach":"Highest heart rate reached during the exercise test.","exang":"Did the patient feel chest pain during the exercise test?","oldpeak":"How much the ST segment drops during exercise compared with rest. Higher numbers suggest less blood flow.","slope":"Shape of the ST segment at peak exercise. Upsloping is the usual healthy pattern.","restecg":"ECG result taken at rest before the exercise test.","ca":"Number of main arteries (0–3) that showed narrowing on an X-ray dye test.","thal":"Result of a nuclear stress test. Fixed defect = permanent problem area. Reversible defect = blood flow drops only during exercise.",}
st.set_page_config(page_title="Heart Disease Risk Classifier",layout="wide")
@st.cache_resource
def load_model():
    return joblib.load(model_path)
@st.cache_data
def load_metrics():
    return json.loads(metrics_path.read_text())
model=load_model()
metrics=load_metrics()
st.title("Heart Disease Risk Classifier")
st.caption("BDA700 Health Analytics · Milestone 2 · Group 19: Aryan Chawla and Hassan Hamze")
st.write("Enter the patient’s details below and click Predict. The model was trained on the UCI Heart Disease (Cleveland) dataset and will return both a class and an estimated probability.")
with st.expander("How to use this app"):
    st.write("Fill in the three sections, then click Predict. You can change any value and run it again to see how the result shifts.")
with st.form("patient_form"):
    col1,col2,col3=st.columns(3)
    with col1:
        st.subheader("Patient & lab values")
        age=st.number_input("Age (years)",min_value=20,max_value=90,value=56,step=1,help=help["age"])
        sex_val=st.selectbox("Sex",list(sex),index=1,help=help["sex"])
        trestbps=st.number_input("Resting blood pressure (mm Hg)",min_value=80,max_value=220,value=130,step=1,help=help["trestbps"])
        chol=st.number_input("Serum cholesterol (mg/dL)",min_value=100,max_value=600,value=241,step=1,help=help["chol"])
        fbs=st.selectbox("Fasting blood sugar above 120 mg/dL",list(yes_no),index=0,help=help["fbs"])
    with col2:
        st.subheader("Symptoms & exercise test")
        cp=st.selectbox("Chest pain type",list(chest_pain),index=3,help=help["cp"])
        thalach=st.number_input("Maximum heart rate (bpm)",min_value=60,max_value=220,value=153,step=1,help=help["thalach"])
        exang=st.selectbox("Exercise-induced angina",list(yes_no),index=0,help=help["exang"])
        oldpeak=st.number_input("ST depression (oldpeak, mm)",min_value=0.0,max_value=7.0,value=0.8,step=0.1,format="%.1f",help=help["oldpeak"])
        slope_val=st.selectbox("Slope of peak exercise ST segment",list(slope),index=0,help=help["slope"])
    with col3:
        st.subheader("Test results")
        restecg=st.selectbox("Resting ECG",list(resting_ecg),index=0,help=help["restecg"])
        ca=st.selectbox("Major vessels colored by fluoroscopy",list(vessels),index=0,help=help["ca"])
        thal_val=st.selectbox("Thallium stress test",list(thal),index=0,help=help["thal"])
    submitted=st.form_submit_button("Predict",type="primary",width="stretch")
if submitted:
    values={"age":float(age),"trestbps":float(trestbps),"chol":float(chol),"thalach":float(thalach),"oldpeak":float(oldpeak),"sex":float(sex[sex_val]),"fbs":float(yes_no[fbs]),"exang":float(yes_no[exang]),"cp":float(chest_pain[cp]),"restecg":float(resting_ecg[restecg]),"slope":float(slope[slope_val]),"ca":float(vessels[ca]),"thal":float(thal[thal_val]),}
    patient=pd.DataFrame([values])[list(model.feature_names_in_)]
    prediction=int(model.predict(patient)[0])
    probability=float(model.predict_proba(patient)[0,1])
    st.subheader("Result")
    result_col,prob_col=st.columns(2)
    result_col.metric("Predicted class","Heart disease" if prediction==1 else "No heart disease")
    prob_col.metric("Estimated probability",f"{probability:.1%}")
    st.progress(probability)
    if prediction==1:
        st.write("This combination of features is more often seen in patients who have heart disease.")
        st.error("The model thinks heart disease is likely for this patient.")
    else:
        st.write("This combination of features is more often seen in patients who do not have heart disease.")
        st.success("The model thinks heart disease is unlikely for this patient.")
with st.expander("Disclaimer"):
    st.caption("This is a student project for learning only. It is not a medical device and should not be used for diagnosis or treatment decisions. Please talk to a qualified healthcare professional.")
with st.expander("Model details and performance"):
    test=metrics["test_metrics"]
    st.write(f"Model: {metrics['model']} (pipeline with imputation, scaling, and one-hot encoding). Trained on {metrics['train_rows']} patients, tested on {metrics['test_rows']}.")
    cv=metrics["cv_results"][metrics["model"]]
    st.write("5-fold cross-validation")
    c1,c2,c3=st.columns(3)
    c1.metric("Accuracy",f"{cv['cv_accuracy']:.3f}")
    c2.metric("F1",f"{cv['cv_f1']:.3f}")
    c3.metric("ROC AUC",f"{cv['cv_roc_auc']:.3f}")
    st.write("Held-out test set")
    m1,m2,m3,m4,m5=st.columns(5)
    m1.metric("Accuracy",f"{test['accuracy']:.3f}")
    m2.metric("Precision",f"{test['precision']:.3f}")
    m3.metric("Recall",f"{test['recall']:.3f}")
    m4.metric("F1",f"{test['f1']:.3f}")
    m5.metric("ROC AUC",f"{test['roc_auc']:.3f}")
    cm=test["confusion_matrix"]
    st.write("Confusion matrix")
    st.table(pd.DataFrame(cm,index=["Actual: no disease","Actual: disease"],columns=["Predicted: no disease","Predicted: disease"]))
    st.caption("Dataset: Janosi et al. (1989), Heart Disease, UCI Machine Learning Repository.")