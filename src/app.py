# --------------------------------------------------------------
# src/app.py – FULL ADMISSION PREDICTOR WEB APP
# --------------------------------------------------------------
import streamlit as st
import joblib
import pandas as pd
import numpy as np
import re
from fpdf import FPDF
import base64
from datetime import datetime

# Load model & features
model = joblib.load('admission_model_final.pkl')
features = joblib.load('feature_list_final.pkl')

# JAMB Validator (same as training)
def norm(txt): return re.sub(r'[^a-z]', '', str(txt).lower()) if pd.notna(txt) else ""

EDUCATION_SUBJECTS = {
    'biology': ['biology', 'chemistry'],
    'chemistry': ['chemistry', 'physics'],
    'physics': ['physics', 'mathematics'],
    'mathematics': ['mathematics'],
    'english': ['literature', 'government'],
    'economics': ['economics', 'government'],
}

JAMB_REQ = {
    'medicine': ['english', 'biology', 'chemistry', 'physics'],
    'law': ['english', 'literature', 'government'],
    'computer': ['english', 'mathematics', 'physics', 'chemistry'],
    'architecture': ['english', 'mathematics', 'physics'],
    'accounting': ['english', 'mathematics', 'economics'],
    'default': ['english']
}

EXTRA_ONE = {
    'architecture': ['chemistry', 'technicaldrawing', 'fineart'],
    'law': ['crs', 'irs', 'history'],
}

def valid_combo(course, utme):
    course_norm = norm(course)
    utme_norm = norm(utme)
    if 'english' not in utme_norm: return False, "Missing English Language"
    first = course_norm.split()[0]

    if 'education' in course_norm:
        subj = next((s for s in EDUCATION_SUBJECTS if s in course_norm), None)
        if subj and not all(s in utme_norm for s in EDUCATION_SUBJECTS[subj]):
            return False, f"Need: {', '.join(EDUCATION_SUBJECTS[subj])}"
        return True, ""

    if first == 'computer':
        req = ['english', 'mathematics', 'physics', 'chemistry']
        if not all(s in utme_norm for s in req):
            return False, "Need: English, Math, Physics, Chemistry"
        return True, ""

    if first == 'architecture':
        core = ['english', 'mathematics', 'physics']
        extra = any(s in utme_norm for s in EXTRA_ONE['architecture'])
        if not (all(s in utme_norm for s in core) and extra):
            return False, "Need: English, Math, Physics + Chem/TD/FA"
        return True, ""

    req = JAMB_REQ.get(first, JAMB_REQ['default'])
    if not all(s in utme_norm for s in req):
        return False, f"Need: {', '.join(req)}"
    return True, ""

# Streamlit App
st.set_page_config(page_title="ARS Nigeria", layout="centered")
st.title("🇳🇬 Nigerian University Admission Predictor")
st.markdown("**JAMB 2024/2025 | 120+ Courses | Real-time Feedback**")

with st.form("admission_form"):
    col1, col2 = st.columns(2)
    with col1:
        name = st.text_input("Full Name")
        utme = st.number_input("UTME Score", 0, 400, 200)
        course = st.text_input("Preferred Course (e.g., Medicine UNILAG)")
        state = st.text_input("State of Origin")
    with col2:
        utme_subjects = st.text_input("UTME Subjects (comma separated)")
        eng = st.selectbox("English Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])
        math = st.selectbox("Math Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])
        phy = st.selectbox("Physics Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])
        chem = st.selectbox("Chemistry Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])
        bio = st.selectbox("Biology Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])
        geo = st.selectbox("Geography Grade", ["A1","B2","B3","C4","C5","C6","D7","E8","F9"])

    submitted = st.form_submit_button("Predict Admission")

    if submitted:
        # Validate
        valid, msg = valid_combo(course, utme_subjects)
        if not valid:
            st.error(f"Subject Combo Error: {msg}")
        else:
            st.success("Subject Combo Valid!")

        # Grade map
        gmap = {'A1':6,'B2':5,'B3':4,'C4':3,'C5':2,'C6':1,'D7':0,'E8':0,'F9':0}
        o_total = gmap[eng] + gmap[math] + gmap[phy] + gmap[chem] + gmap[bio] + gmap[geo]

        # Features
        X_input = pd.DataFrame([{
            'utme_score': utme,
            'o_level_total': o_total,
            'catchment_bonus': 10 if state in ['Lagos','Oyo'] and 'UNILAG' in course else 0,
            'competition_index': 0.5,
            'valid_subject_combo': 1 if valid else 0,
            'above_cutoff': 1 if utme/4 >= 50 else 0,
            'english_language_grade': gmap[eng],
            'mathematics_grade': gmap[math],
            'physics_grade': gmap[phy],
            'chemistry_grade': gmap[chem],
            'biology_grade': gmap[bio],
            'geography_grade': gmap[geo]
        }])[features]

        # Predict
        prob = model.predict_proba(X_input)[0][1]
        pred = "ADMITTED" if prob > 0.5 else "NOT ADMITTED"

        st.subheader(f"Result: **{pred}**")
        st.metric("Admission Chance", f"{prob:.1%}")

        # PDF Letter
        if pred == "ADMITTED":
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Arial", "B", 16)
            pdf.cell(0, 10, "ADMISSION LETTER", ln=1, align='C')
            pdf.set_font("Arial", size=12)
            pdf.ln(10)
            pdf.cell(0, 10, f"Dear {name},", ln=1)
            pdf.cell(0, 10, f"Congratulations! You have been offered admission to study", ln=1)
            pdf.cell(0, 10, f"{course.upper()}.", ln=1)
            pdf.ln(5)
            pdf.cell(0, 10, f"UTME Score: {utme} | O'Level: {o_total}/40", ln=1)
            pdf.cell(0, 10, f"Admission Probability: {prob:.1%}", ln=1)
            pdf.ln(10)
            pdf.cell(0, 10, "Registrar", ln=1)

            pdf_output = "admission_letter.pdf"
            pdf.output(pdf_output)

            with open(pdf_output, "rb") as f:
                st.download_button("Download Admission Letter (PDF)", f, "admission_letter.pdf")