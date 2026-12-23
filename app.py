"""Attrition Studio | Streamlit portfolio demonstration."""
import html

import pandas as pd
import sklearn
import streamlit as st

from src.evaluation import evaluate, read_dataset
from src.model import FIELDS, TRAINING_VERSION, feature_importance, load_bundle, predict

st.set_page_config(page_title="Attrition Studio", page_icon="📊", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
    .block-container { max-width: 1400px; padding-top: 2rem; padding-bottom: 3rem; }
    [data-testid="stSidebar"] { border-right: 1px solid #263348; }
    .hero { border: 1px solid #2A3C50; border-radius: 22px; padding: 26px 30px;
            background: linear-gradient(115deg, #17283A 0%, #133833 100%);
            margin: 0 0 1.4rem; }
    .hero h1 { font-size: clamp(1.8rem, 4vw, 2.8rem); letter-spacing: -.045em;
               margin: 0 0 6px; line-height: 1.15; color: #F1F5F9; }
    .hero p { margin: 0; color: #B7C9D5; font-size: 1.02rem; }
    .brand { font-size: 1.4rem; color: #5EEAD4; font-weight: 750; letter-spacing: -.035em; }
    .result-card { border: 1px solid #2D4650; background: #132830;
                   border-radius: 18px; padding: 22px; margin-bottom: 14px; }
    .result-label { color: #B9D0D6; font-size: .85rem; }
    .result-value { color: #5EEAD4; font-weight: 760; font-size: 2.75rem; line-height: 1.2;
                    letter-spacing: -.055em; font-variant-numeric: tabular-nums; }
    .result-pred { margin: 12px 0 0; color: #F1F5F9; font-weight: 600; font-size: 1.1rem; }
    [data-testid="stMetric"] { padding: 16px 18px; border: 1px solid #29374B;
        border-radius: 14px; background: #142031; }
    div[data-testid="stForm"] { padding: 18px; border-radius: 18px; border-color: #29374B; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] { padding: 8px 12px; }
    .stButton button, .stFormSubmitButton button { border-radius: 12px; min-height: 44px; }
</style>
""", unsafe_allow_html=True)


LABELS = {
    "Age": "Age (years)", "BusinessTravel": "Business travel", "DailyRate": "Daily rate",
    "Department": "Department", "DistanceFromHome": "Distance from home (dataset units)",
    "Education": "Education level", "EducationField": "Education field",
    "EnvironmentSatisfaction": "Environment satisfaction", "Gender": "Gender",
    "HourlyRate": "Hourly rate", "JobInvolvement": "Job involvement", "JobLevel": "Job level",
    "JobRole": "Job role", "JobSatisfaction": "Job satisfaction", "MaritalStatus": "Marital status",
    "MonthlyIncome": "Monthly income", "MonthlyRate": "Monthly rate",
    "NumCompaniesWorked": "Companies worked for", "OverTime": "Overtime",
    "PercentSalaryHike": "Salary increase (%)", "PerformanceRating": "Performance rating",
    "RelationshipSatisfaction": "Relationship satisfaction", "StockOptionLevel": "Stock option level",
    "TotalWorkingYears": "Total working years", "TrainingTimesLastYear": "Training sessions last year",
    "WorkLifeBalance": "Work–life balance", "YearsAtCompany": "Years at company",
    "YearsInCurrentRole": "Years in current role", "YearsSinceLastPromotion": "Years since last promotion",
    "YearsWithCurrManager": "Years with current manager",
}
GROUPS = {
    "Profile": ["Age", "Gender", "MaritalStatus", "Education", "EducationField", "DistanceFromHome"],
    "Work": ["Department", "JobRole", "JobLevel", "BusinessTravel", "OverTime",
             "JobSatisfaction", "EnvironmentSatisfaction", "JobInvolvement",
             "RelationshipSatisfaction", "WorkLifeBalance", "PerformanceRating"],
    "Pay": ["MonthlyIncome", "DailyRate", "HourlyRate", "MonthlyRate", "PercentSalaryHike", "StockOptionLevel"],
    "Experience": ["TotalWorkingYears", "NumCompaniesWorked", "YearsAtCompany", "YearsInCurrentRole",
                   "YearsSinceLastPromotion", "YearsWithCurrManager", "TrainingTimesLastYear"],
}
LEVEL_HELP = {
    "Education": "1 = Below college; 2 = College; 3 = Bachelor; 4 = Master; 5 = Doctor.",
    "PerformanceRating": "Observed dataset values: 3 = Excellent, 4 = Outstanding.",
    "JobInvolvement": "1 = Low to 4 = Very high.",
    "JobSatisfaction": "1 = Low to 4 = Very high.",
    "EnvironmentSatisfaction": "1 = Low to 4 = Very high.",
    "RelationshipSatisfaction": "1 = Low to 4 = Very high.",
    "WorkLifeBalance": "1 = Bad, 2 = Good, 3 = Better, 4 = Best.",
    "MonthlyIncome": "Use the units of the supplied training dataset; no currency conversion is applied.",
}
TRAVEL_LABELS = {"Non-Travel": "Non-travel", "Travel_Rarely": "Travel rarely", "Travel_Frequently": "Travel frequently"}


def hero(title, description):
    st.markdown(f'<div class="hero"><h1>{html.escape(title)}</h1><p>{html.escape(description)}</p></div>',
                unsafe_allow_html=True)


def field_widget(name):
    spec = FIELDS[name]
    args = {"label": LABELS[name], "key": f"input_{name}", "help": LEVEL_HELP.get(name)}
    if spec["type"] == "category":
        return st.selectbox(options=spec["options"], index=spec["options"].index(spec["default"]),
                            format_func=lambda x: TRAVEL_LABELS.get(x, x), **args)
    return st.number_input(min_value=spec["min"], max_value=spec["max"], value=spec["default"],
                           step=1, **args)


def predictor_page():
    hero("Employee attrition prediction", "Explore your Random Forest model using an illustrative employee profile.")
    st.info("Portfolio demonstration only. Do not use this model to make employment decisions or assess real employees.")
    left, right = st.columns([1.7, 1], gap="large")
    with left:
        st.subheader("Employee profile")
        st.caption("Complete the four tabs, then run the model. Defaults are an illustrative profile, not a real employee.")
        with st.form("profile"):
            values = {}
            tabs = st.tabs(list(GROUPS))
            for tab, names in zip(tabs, GROUPS.values()):
                with tab:
                    cols = st.columns(2)
                    for i, name in enumerate(names):
                        with cols[i % 2]:
                            values[name] = field_widget(name)
            submitted = st.form_submit_button("Generate prediction", type="primary", width="stretch")
        if submitted:
            try:
                st.session_state["prediction"] = predict(values)
                st.session_state.pop("prediction_error", None)
            except Exception as exc:
                st.session_state.pop("prediction", None)
                st.session_state["prediction_error"] = str(exc) if isinstance(exc, ValueError) else "Inference failed. Check the model environment and server logs."
                if not isinstance(exc, ValueError):
                    import logging
                    logging.exception("Model inference failed")
    with right:
        st.subheader("Prediction")
        if "prediction_error" in st.session_state:
            st.error(st.session_state["prediction_error"])
        result = st.session_state.get("prediction")
        if result:
            label = "Attrition (Yes)" if result["label"] == "Yes" else "No attrition (No)"
            st.markdown(f'<div class="result-card"><div class="result-label">Model score for attrition</div>'
                        f'<div class="result-value">{result["leave_score"]:.1%}</div>'
                        f'<div class="result-pred">Predicted class: {label}</div></div>',
                        unsafe_allow_html=True)
            st.caption("No attrition")
            st.progress(result["stay_score"], text=f'{result["stay_score"]:.1%}')
            st.caption("Attrition")
            st.progress(result["leave_score"], text=f'{result["leave_score"]:.1%}')
            st.caption("Scores are model outputs, not calibrated probabilities of a person's future behavior.")
            st.warning("The classifier misses most actual attrition cases on the notebook's holdout split. A low score should not be treated as reassurance.")
        else:
            with st.container(border=True):
                st.write("**Ready for inference**")
                st.caption("Submit the profile to view the predicted class and both model scores.")
        with st.expander("How inference works"):
            st.write("The app validates all 30 features, applies the saved ColumnTransformer, and calls the saved Random Forest. No model retraining or new encoding is performed.")


def evaluation_page():
    hero("Model performance", "Review holdout results before interpreting any model prediction.")
    ev = evaluate()
    cols = st.columns(4)
    for col, title, value in zip(cols, ["Accuracy", "Attrition recall", "Balanced accuracy", "Holdout records"],
                                 [f'{ev["accuracy"]:.1%}', f'{ev["recall"]:.1%}', f'{ev["balanced_accuracy"]:.1%}', str(ev["test_rows"])]):
        col.metric(title, value)
    st.warning(f'The saved model detects {ev["true_leave"]} of {ev["actual_leave"]} actual attrition cases in this holdout. '
               f'Always predicting No would already achieve {ev["baseline"]:.1%} accuracy. This is not a production-ready HR classifier.')
    a, b = st.columns([1, 1], gap="large")
    with a:
        st.subheader("Confusion matrix")
        matrix = pd.DataFrame(ev["matrix"], index=["Actual: No", "Actual: Yes"],
                              columns=["Predicted: No", "Predicted: Yes"])
        st.dataframe(matrix, width="stretch")
        st.caption("Computed from the supplied CSV and original random_state=42, 80/20 split; not an external validation set.")
        st.metric("Attrition precision", f'{ev["precision"]:.1%}')
        st.metric("Attrition F1 score", f'{ev["f1"]:.3f}')
        st.caption("The notebook records 87.41% accuracy and 7.69% attrition recall. The supplied saved artifacts produce different results even with scikit-learn 1.9.0; the dashboard reports the recomputed scores.")
    with b:
        st.subheader("Top transformed features")
        top = feature_importance().head(10).copy()
        top["Feature"] = top["Feature"].str.replace(r"^(ohe|scaling)__", "", regex=True)
        st.bar_chart(top.set_index("Feature"), horizontal=True, color="#5EEAD4")
        st.caption("Global impurity-based model importance; not an explanation of individual predictions or a causal relationship.")
    st.subheader("Dataset snapshot")
    data = read_dataset()
    c1, c2, c3 = st.columns(3)
    c1.metric("Dataset rows", f'{len(data):,}')
    c2.metric("Input features", ev["features"])
    c3.metric("Attrition prevalence", f'{(data.Attrition == "Yes").mean():.1%}')
    counts = data["Attrition"].value_counts().rename_axis("Attrition").reset_index(name="Records")
    st.bar_chart(counts.set_index("Attrition"), color="#5EEAD4")


def about_page():
    hero("Model details", "Original training artifacts, feature schema, and responsible-use notes.")
    _, model, mismatch = load_bundle()
    cols = st.columns(3)
    cols[0].metric("Estimators", model.n_estimators)
    cols[1].metric("Max depth", model.max_depth)
    cols[2].metric("Criterion", model.criterion.upper())
    st.subheader("Inference pipeline")
    st.markdown("**Validated profile → Saved preprocessor → Saved Random Forest → Class and scores**")
    st.write("The target mapping follows the supplied notebook: No = 0, Yes = 1.")
    st.write(f"Model serialization version: scikit-learn {TRAINING_VERSION}. Runtime: {sklearn.__version__}.")
    if mismatch:
        st.warning("The runtime version differs from the serialized model. Use the exact training version when possible.")
    st.subheader("Limitations")
    st.markdown("""
- This is a learning and portfolio project, not an employment decision system.
- Age, gender and marital status are part of the original feature set. No fairness, privacy or external validity assessment has been performed.
- Some categories from the dataset were not retained by the saved one-hot encoder; it is configured to ignore unknown categories.
- The holdout is small and class-imbalanced. Attrition recall is particularly poor; scores are not calibrated.
- The notebook does not establish that the supplied preprocessor was fitted exclusively on training records.
- The bundle uses trusted local pickle files. Never load an untrusted model file.
""")
    st.subheader("Feature schema")
    rows = [{"Feature": name, "Input": spec["type"],
             "Allowed values": ", ".join(spec["options"]) if spec["type"] == "category" else f'{spec["min"]} – {spec["max"]}'}
            for name, spec in FIELDS.items()]
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)


with st.sidebar:
    st.markdown('<div class="brand">Attrition Studio</div>', unsafe_allow_html=True)
    st.caption("Random Forest · ML portfolio")
    page = st.radio("Navigation", ["Predict", "Performance", "Model details"], label_visibility="collapsed")
    st.divider()
    st.caption(f"Runtime: scikit-learn {sklearn.__version__}")
    st.caption("Educational demonstration")

try:
    _, _, mismatch = load_bundle()
except Exception:
    import logging
    logging.exception("Could not load model artifacts")
    st.error("Unable to load the model. Ensure both bundled artifacts are present and install the dependencies in requirements.txt.")
    st.stop()

if mismatch:
    st.warning(f"Compatibility mode: model saved with scikit-learn {TRAINING_VERSION}; runtime {sklearn.__version__}. "
               "Predictions are for demonstration. Match the training version for reproducibility.")

if page == "Predict":
    predictor_page()
elif page == "Performance":
    evaluation_page()
else:
    about_page()
