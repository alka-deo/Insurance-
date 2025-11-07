import streamlit as st
import pandas as pd
import numpy as np

# ---------------------------
# SAFE DATA UPLOAD FUNCTION
# ---------------------------
def load_data(uploaded_file):
    try:
        # Read file safely
        df = pd.read_csv(uploaded_file)

        # Clean and normalize column names
        df.columns = df.columns.astype(str)
        df.columns = df.columns.str.strip()
        df.columns = df.columns.str.replace('\n', '', regex=False)
        df.columns = df.columns.str.replace('\r', '', regex=False)
        df.columns = df.columns.str.replace(' ', '', regex=False)
        df.columns = df.columns.str.lower()

        # Try to detect the Attrition column automatically
        possible_labels = ['attrition', 'employeeattrition', 'employee_attrition']
        target_col = None
        for col in df.columns:
            if col.lower() in possible_labels:
                target_col = col
                break

        # If still not found, raise friendly Streamlit error
        if target_col is None:
            st.error("❌ Could not find the 'Attrition' column. "
                     "Please make sure your CSV includes a column named 'Attrition' or 'Employee Attrition'.")
            st.stop()

        # Drop rows with nulls in 'PI ANNU' (ignore this column for analysis)
        pi_cols = [c for c in df.columns if 'piannu' in c.lower() or 'pi_annu' in c.lower()]
        if len(pi_cols) > 0:
            df = df.dropna(subset=pi_cols)

        return df, target_col

    except Exception as e:
        st.error(f"⚠️ Error loading file: {e}")
        st.stop()


# ---------------------------
# MAIN STREAMLIT APP STARTS
# ---------------------------
st.set_page_config(page_title="Employee Attrition Dashboard", layout="wide")

st.title("🏢 Employee Attrition Prediction Dashboard")

uploaded_file = st.file_uploader("📂 Upload Employee Dataset (CSV)", type=["csv"])

if uploaded_file:
    df, target_col = load_data(uploaded_file)
    st.success(f"✅ Data loaded successfully! Detected target column: **{target_col}**")
    st.write("### Sample of your uploaded data:")
    st.dataframe(df.head())
else:
    st.info("👆 Please upload a dataset to begin.")
