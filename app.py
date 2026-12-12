# app.py — friendly Streamlit UI for Online Purchase Intent
# Run: streamlit run app.py
# Needs: xgb_smote_tuned.joblib (or xgb_inference.joblib) next to this file.

import os, sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Online Purchase Intent Scorer", page_icon="🛒", layout="centered")

# ---------- Sidebar: model + environment ----------
MODEL_PATH = "xgb_smote_tuned.joblib"   # change to "xgb_inference.joblib" if you exported a pure sklearn pipeline

st.sidebar.title("⚙️ Settings")
threshold = st.sidebar.slider("Decision threshold", 0.0, 1.0, 0.50, 0.01,
                              help="Probability cutoff to classify a session as a purchase (1).")

# Show versions to avoid pickle mismatch
try:
    import sklearn, imblearn, xgboost, pandas, numpy, joblib as _jb
    st.sidebar.caption("Versions in this environment")
    st.sidebar.code({
        "python": sys.version.split()[0],
        "sklearn": sklearn.__version__,
        "imblearn": getattr(imblearn, "__version__", "n/a"),
        "xgboost": xgboost.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "joblib": _jb.__version__,
    }, language="python")
except Exception:
    pass

# ---------- Load model ----------
@st.cache_resource(show_spinner=False)
def load_model(path: str):
    return joblib.load(path)

if not os.path.exists(MODEL_PATH):
    st.error(f"Model file not found: `{MODEL_PATH}`.\nPlace it next to app.py.")
    st.stop()

with st.spinner("Loading model..."):
    model = load_model(MODEL_PATH)

st.success("Model loaded")

# ---------- Schema & tooltips ----------
FEATURES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues", "SpecialDay",
    "Month", "OperatingSystems", "Browser", "Region", "TrafficType",
    "VisitorType", "Weekend"
]

MONTH_OPTS = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
VISITOR_OPTS = ["Returning_Visitor", "New_Visitor", "Other"]

TIP = {
    "Administrative": "Count of administrative pages visited (like account, login, policy).",
    "Administrative_Duration": "Total seconds spent on administrative pages.",
    "Informational": "Count of informational pages (FAQ, support, info).",
    "Informational_Duration": "Total seconds on informational pages.",
    "ProductRelated": "Count of product pages visited in the session.",
    "ProductRelated_Duration": "Total seconds on product pages.",
    "BounceRates": "Share of single-page sessions (0–1) — higher usually means low intent.",
    "ExitRates": "Probability of leaving from a specific page (0–1).",
    "PageValues": "Average value of pages visited before a transaction — higher means closer to purchase.",
    "SpecialDay": "Closeness to a special day (0–1) — closer to 1 near major events/holidays.",
    "Month": "Month of the session.",
    "OperatingSystems": "OS category ID (1–8 in dataset).",
    "Browser": "Browser category ID (1–13).",
    "Region": "Geographic region ID (1–9).",
    "TrafficType": "Traffic source ID (1–20).",
    "VisitorType": "Returning vs New vs Other.",
    "Weekend": "Whether the session occurred on a weekend.",
    "threshold": "Cutoff for turning probability into a class prediction."
}

# ---------- Presets ----------
PRESETS = {
    "— choose a preset —": {},
    "Returning buyer (high intent)": dict(
        ProductRelated=35, ProductRelated_Duration=2000.0, PageValues=18.0,
        BounceRates=0.005, ExitRates=0.03, Month="Nov", VisitorType="Returning_Visitor", Weekend=False,
        Administrative=1, Administrative_Duration=30.0, Informational=0, Informational_Duration=0.0,
        SpecialDay=0.2, OperatingSystems=2, Browser=2, Region=3, TrafficType=2
    ),
    "Window shopper (low intent)": dict(
        ProductRelated=4, ProductRelated_Duration=180.0, PageValues=0.0,
        BounceRates=0.15, ExitRates=0.20, Month="Aug", VisitorType="New_Visitor", Weekend=True,
        Administrative=0, Administrative_Duration=0.0, Informational=1, Informational_Duration=60.0,
        SpecialDay=0.0, OperatingSystems=2, Browser=2, Region=3, TrafficType=3
    ),
    "New visitor, high product interest": dict(
        ProductRelated=25, ProductRelated_Duration=1600.0, PageValues=10.0,
        BounceRates=0.01, ExitRates=0.05, Month="May", VisitorType="New_Visitor", Weekend=False,
        Administrative=0, Administrative_Duration=0.0, Informational=0, Informational_Duration=0.0,
        SpecialDay=0.0, OperatingSystems=2, Browser=2, Region=2, TrafficType=1
    ),
}

def apply_preset(preset: str):
    if preset not in PRESETS or not PRESETS[preset]:
        return
    vals = PRESETS[preset]
    for k, v in vals.items():
        st.session_state[k] = v

# ---------- Tabs ----------
tabs = st.tabs(["🔹 Single Prediction", "📦 Batch (CSV)"])

# ===================== Single Prediction =====================
with tabs[0]:
    st.title("🛒 Online Purchase Intent — Predictor")
    st.caption("Fill the simple fields below. Advanced fields are tucked away in an expander.")

    preset_choice = st.selectbox("Presets", list(PRESETS.keys()))
    if st.button("Apply preset"):
        apply_preset(preset_choice)
        st.experimental_rerun()

    with st.form("single_form"):
        st.subheader("Simple inputs")
        c1, c2 = st.columns(2)

        with c1:
            PageValues = st.number_input(
                "PageValues", min_value=0.0, max_value=400.0, value=st.session_state.get("PageValues", 5.0), step=0.5,
                help=TIP["PageValues"]
            )
            ProductRelated = st.number_input(
                "ProductRelated (count)", min_value=0, max_value=800, value=st.session_state.get("ProductRelated", 20), step=1,
                help=TIP["ProductRelated"]
            )
            ProductRelated_Duration = st.number_input(
                "ProductRelated_Duration (sec)", min_value=0.0, max_value=70000.0, value=st.session_state.get("ProductRelated_Duration", 800.0), step=10.0,
                help=TIP["ProductRelated_Duration"]
            )
            BounceRates = st.number_input(
                "BounceRates (0–1)", min_value=0.0, max_value=1.0, value=st.session_state.get("BounceRates", 0.01), step=0.001, format="%.4f",
                help=TIP["BounceRates"]
            )

        with c2:
            ExitRates = st.number_input(
                "ExitRates (0–1)", min_value=0.0, max_value=1.0, value=st.session_state.get("ExitRates", 0.05), step=0.001, format="%.4f",
                help=TIP["ExitRates"]
            )
            Month = st.selectbox(
                "Month", MONTH_OPTS, index=MONTH_OPTS.index(st.session_state.get("Month", "Nov")) if st.session_state.get("Month", "Nov") in MONTH_OPTS else 0,
                help=TIP["Month"]
            )
            VisitorType = st.selectbox(
                "VisitorType", VISITOR_OPTS, index=max(0, VISITOR_OPTS.index(st.session_state.get("VisitorType", "Returning_Visitor"))),
                help=TIP["VisitorType"]
            )
            Weekend = st.checkbox("Weekend", value=bool(st.session_state.get("Weekend", False)), help=TIP["Weekend"])

        # ------- Advanced in expander -------
        with st.expander("Advanced settings"):
            st.caption("These rarely need changing for quick scoring.")
            c3, c4 = st.columns(2)
            with c3:
                Administrative = st.number_input(
                    "Administrative (count)", min_value=0, max_value=50, value=st.session_state.get("Administrative", 1), step=1,
                    help=TIP["Administrative"]
                )
                Administrative_Duration = st.number_input(
                    "Administrative_Duration (sec)", min_value=0.0, max_value=4000.0, value=st.session_state.get("Administrative_Duration", 60.0), step=5.0,
                    help=TIP["Administrative_Duration"]
                )
                Informational = st.number_input(
                    "Informational (count)", min_value=0, max_value=50, value=st.session_state.get("Informational", 0), step=1,
                    help=TIP["Informational"]
                )
                Informational_Duration = st.number_input(
                    "Informational_Duration (sec)", min_value=0.0, max_value=3000.0, value=st.session_state.get("Informational_Duration", 0.0), step=5.0,
                    help=TIP["Informational_Duration"]
                )
                SpecialDay = st.number_input(
                    "SpecialDay (0–1)", min_value=0.0, max_value=1.0, value=st.session_state.get("SpecialDay", 0.0), step=0.05,
                    help=TIP["SpecialDay"]
                )
            with c4:
                OperatingSystems = st.number_input(
                    "OperatingSystems (int)", min_value=1, max_value=8, value=int(st.session_state.get("OperatingSystems", 2)), step=1,
                    help=TIP["OperatingSystems"]
                )
                Browser = st.number_input(
                    "Browser (int)", min_value=1, max_value=13, value=int(st.session_state.get("Browser", 2)), step=1,
                    help=TIP["Browser"]
                )
                Region = st.number_input(
                    "Region (int)", min_value=1, max_value=9, value=int(st.session_state.get("Region", 3)), step=1,
                    help=TIP["Region"]
                )
                TrafficType = st.number_input(
                    "TrafficType (int)", min_value=1, max_value=20, value=int(st.session_state.get("TrafficType", 2)), step=1,
                    help=TIP["TrafficType"]
                )

            st.caption("ℹ️ Hover the little ⓘ icons next to each field to see what they mean.")

        submitted = st.form_submit_button("Predict")

    # ------- Prediction -------
    if submitted:
        row = pd.DataFrame([{
            "Administrative": Administrative,
            "Administrative_Duration": Administrative_Duration,
            "Informational": Informational,
            "Informational_Duration": Informational_Duration,
            "ProductRelated": ProductRelated,
            "ProductRelated_Duration": ProductRelated_Duration,
            "BounceRates": BounceRates,
            "ExitRates": ExitRates,
            "PageValues": PageValues,
            "SpecialDay": SpecialDay,
            "Month": Month,
            "OperatingSystems": int(OperatingSystems),
            "Browser": int(Browser),
            "Region": int(Region),
            "TrafficType": int(TrafficType),
            "VisitorType": VisitorType,
            "Weekend": bool(Weekend),
        }])[FEATURES]

        try:
            if hasattr(model, "predict_proba"):
                prob = float(model.predict_proba(row)[:, 1][0])
            else:
                # Fallback for models without predict_proba
                score = float(model.decision_function(row)[0])
                # map score to 0..1 via logistic
                prob = 1 / (1 + np.exp(-score))
        except Exception as e:
            st.error("Prediction failed. Check versions/model file.")
            st.exception(e)
            st.stop()

        pred = int(prob >= threshold)

        # Display clean result
        st.markdown("---")
        st.subheader("Result")
        st.metric("Purchase probability", f"{prob:.3%}")
        st.markdown(f"**Decision @ {threshold:.2f}:** {'🟢 Purchase (1)' if pred==1 else '🔵 No Purchase (0)'}")

        with st.expander("Show input row"):
            st.dataframe(row)

# ===================== Batch (CSV) =====================
with tabs[1]:
    st.subheader("Batch predictions from CSV")
    st.caption(f"Required columns: {FEATURES} (no `Revenue`).")

    # Downloadable template
    template = pd.DataFrame([{
        "Administrative": 1, "Administrative_Duration": 60.0,
        "Informational": 0, "Informational_Duration": 0.0,
        "ProductRelated": 20, "ProductRelated_Duration": 800.0,
        "BounceRates": 0.01, "ExitRates": 0.05, "PageValues": 5.0, "SpecialDay": 0.0,
        "Month": "Nov", "OperatingSystems": 2, "Browser": 2, "Region": 3, "TrafficType": 2,
        "VisitorType": "Returning_Visitor", "Weekend": False
    }])[FEATURES]
    st.download_button("Download CSV template", template.to_csv(index=False).encode("utf-8"),
                       file_name="template_sessions.csv", mime="text/csv")

    file = st.file_uploader("Upload CSV", type=["csv"])
    thr = st.slider("Decision threshold (batch)", 0.0, 1.0, threshold, 0.01, key="thr_batch",
                    help=TIP["threshold"])

    if file:
        data = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in data.columns]
        if missing:
            st.error(f"Missing required columns: {missing}")
        else:
            data = data[FEATURES]
            try:
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(data)[:, 1]
                else:
                    scores = model.decision_function(data)
                    probs = 1 / (1 + np.exp(-scores))
            except Exception as e:
                st.error("Batch prediction failed.")
                st.exception(e)
                st.stop()

            preds = (probs >= thr).astype(int)
            out = data.copy()
            out["purchase_prob"] = probs
            out["prediction"] = preds

            st.success("Scored!")
            st.dataframe(out.head(20))

            st.download_button("Download predictions CSV",
                               data=out.to_csv(index=False).encode("utf-8"),
                               file_name="predictions.csv", mime="text/csv")
