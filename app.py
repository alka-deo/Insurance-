import streamlit as st
import pandas as pd, numpy as np
import matplotlib.pyplot as plt, seaborn as sns
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, auc)
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import LabelEncoder
import io

st.set_page_config(page_title="Attrition Analytics Dashboard", layout="wide")

def load_data(uploaded_file):
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file)
    else:
        try:
            df = pd.read_csv("EA.csv")
        except Exception:
            st.error("No dataset found. Please upload CSV or add EA.csv to repo.")
            return None
    return df

def find_column(df, keywords):
    for k in keywords:
        for c in df.columns:
            if k.lower() == c.lower():
                return c
    for k in keywords:
        for c in df.columns:
            if k.lower() in c.lower():
                return c
    return None

def preprocess(df, target_col):
    X = df.drop(columns=[target_col]).copy()
    y = df[target_col].copy()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()
    if len(num_cols) > 0:
        X[num_cols] = X[num_cols].fillna(X[num_cols].median())
    if len(cat_cols) > 0:
        X[cat_cols] = X[cat_cols].fillna("Missing")
        X = pd.get_dummies(X, columns=cat_cols, drop_first=True)
    if y.dtype == object or not np.issubdtype(y.dtype, np.number):
        le = LabelEncoder()
        y = le.fit_transform(y)
        return X, y, le
    return X, y, None

def align_new_data(X_train, X_new):
    missing = set(X_train.columns) - set(X_new.columns)
    for c in missing:
        X_new[c] = 0
    extra = set(X_new.columns) - set(X_train.columns)
    if extra:
        X_new = X_new.drop(columns=list(extra))
    return X_new[X_train.columns]

def compute_metrics(model, X_test, y_test):
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred)
    auc_val = None
    if hasattr(model, "predict_proba"):
        try:
            probs = model.predict_proba(X_test)[:,1]
            auc_val = roc_auc_score(y_test, probs)
        except Exception:
            auc_val = None
    return {"accuracy":acc, "precision":prec, "recall":rec, "f1":f1, "cm":cm, "auc":auc_val}

def safe_bool_attrition(series):
    def conv(x):
        if pd.isna(x):
            return 0
        s = str(x).strip().lower()
        if s in ["yes","y","true","1"]:
            return 1
        return 0
    return series.apply(conv)

st.title("Employee Attrition Analytics — Streamlit")
st.markdown("Upload your CSV (or keep EA.csv in repo). PI ANNU nulls are ignored where relevant.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
df = load_data(uploaded_file)
if df is None:
    st.stop()

target_col = find_column(df, ["Attrition", "attrition"])
jobrole_col = find_column(df, ["JobRole", "jobrole", "job role", "role"])
satisfaction_col = find_column(df, ["JobSatisfaction", "Satisfaction", "EnvironmentSatisfaction", "WorkLifeBalance"])
pi_annu_col = find_column(df, ["PI ANNU", "PI_ANNU", "PI ANNUAL", "PI_ANNUAL"])
income_col = find_column(df, ["MonthlyIncome", "Salary", "Income", "PI ANNU", "PI_ANNU"])

if target_col is None:
    st.error("Could not find 'Attrition' column.")
    st.stop()

st.sidebar.header("Filters")
if jobrole_col is not None:
    roles = sorted(df[jobrole_col].dropna().unique().tolist())
    selected_roles = st.sidebar.multiselect("Job Role (multi-select)", roles, default=roles)
else:
    selected_roles = None

if satisfaction_col is not None and pd.api.types.is_numeric_dtype(df[satisfaction_col]):
    smin = int(df[satisfaction_col].min())
    smax = int(df[satisfaction_col].max())
    sat_range = st.sidebar.slider("Satisfaction range", smin, smax, (smin, smax))
else:
    sat_range = None

df_filtered = df.copy()
if selected_roles is not None and jobrole_col in df.columns:
    df_filtered = df_filtered[df_filtered[jobrole_col].isin(selected_roles)]
if sat_range is not None and satisfaction_col in df_filtered.columns:
    df_filtered = df_filtered[(df_filtered[satisfaction_col] >= sat_range[0]) & (df_filtered[satisfaction_col] <= sat_range[1])]

tabs = st.tabs(["Dashboard", "Modeling", "Predict & Download"])

with tabs[0]:
    st.header("Dashboard")
    c1,c2,c3,c4 = st.columns(4)
    total = len(df_filtered)
    attrited = safe_bool_attrition(df_filtered[target_col]).sum()
    c1.metric("Total employees", total)
    c2.metric("Attrited employees", int(attrited))
    c3.metric("Attrition rate", f"{(attrited/total*100):.2f}%" if total else "0%")
    c4.metric("Filtered rows", len(df_filtered))

    st.subheader("1) Attrition rate by Job Role (bar)")
    if jobrole_col is not None:
        grp = df_filtered.groupby(jobrole_col).agg(total=('EmployeeNumber' if 'EmployeeNumber' in df_filtered.columns else jobrole_col, 'count'))
        attr_counts = df_filtered.groupby(jobrole_col)[target_col].apply(lambda x: safe_bool_attrition(x).sum())
        grp = grp.join(attr_counts.rename("attrited"))
        grp['attrition_rate'] = grp['attrited'] / grp['total']
        grp = grp.reset_index().sort_values('attrition_rate', ascending=False)
        fig, ax = plt.subplots(figsize=(10,4))
        sns.barplot(data=grp, x=jobrole_col, y='attrition_rate', palette='vlag', ax=ax)
        plt.xticks(rotation=45, ha='right')
        for i,row in grp.iterrows():
            ax.text(i, row['attrition_rate']+0.005, f"{int(row['attrited'])}/{int(row['total'])}", ha='center', fontsize=9)
        st.pyplot(fig)
    else:
        st.info("Job role column not found.")

    st.subheader("2) Attrition vs PI ANNU (PI ANNU nulls ignored)")
    if pi_annu_col is not None and pd.api.types.is_numeric_dtype(df_filtered[pi_annu_col]):
        tmp = df_filtered[[pi_annu_col, target_col]].dropna(subset=[pi_annu_col]).copy()
        tmp['_attr'] = safe_bool_attrition(tmp[target_col])
        fig, ax = plt.subplots(figsize=(8,4))
        sns.kdeplot(data=tmp, x=pi_annu_col, hue='_attr', fill=True, common_norm=False, alpha=0.4, ax=ax)
        st.pyplot(fig)
    else:
        st.info("PI ANNU not found or non-numeric.")

    st.subheader("3) Satisfaction vs Tenure with attrition overlay")
    tenure_col = find_column(df_filtered, ["YearsAtCompany", "Years At Company", "Tenure"])
    if satisfaction_col is not None and tenure_col is not None and pd.api.types.is_numeric_dtype(df_filtered[satisfaction_col]):
        tmp = df_filtered[[satisfaction_col, tenure_col, target_col]].dropna()
        tmp['_attr'] = safe_bool_attrition(tmp[target_col])
        fig, ax = plt.subplots(figsize=(7,5))
        sns.scatterplot(data=tmp, x=tenure_col, y=satisfaction_col, hue='_attr', palette={0:'green',1:'red'}, alpha=0.6, ax=ax)
        for label, group in tmp.groupby('_attr'):
            g = group.sort_values(tenure_col)
            if len(g) > 5:
                rolling = g.groupby(tenure_col)[satisfaction_col].mean().rolling(window=3, min_periods=1).mean()
                ax.plot(rolling.index, rolling.values, linestyle='--' if label==1 else '-', color='red' if label==1 else 'green')
        st.pyplot(fig)
    else:
        st.info("Satisfaction or tenure missing.")

    st.subheader("4) Correlation heatmap - top numeric features")
    num_df = df_filtered.select_dtypes(include=[np.number]).copy()
    if not num_df.empty:
        if target_col not in num_df.columns:
            num_df['_attr'] = safe_bool_attrition(df_filtered[target_col])
        corr = num_df.corr().abs().sort_values(by=target_col if target_col in num_df.columns else '_attr', axis=0).head(12)
        fig, ax = plt.subplots(figsize=(8,6))
        sns.heatmap(num_df[corr.index].corr(), annot=True, cmap='coolwarm', ax=ax)
        st.pyplot(fig)
    else:
        st.info("No numeric features for correlation.")

    st.subheader("5) Satisfaction distribution by Job Role & Attrition (violin)")
    if jobrole_col is not None and satisfaction_col is not None:
        tmp = df_filtered[[jobrole_col, satisfaction_col, target_col]].dropna()
        tmp['_attr_label'] = tmp[target_col].apply(lambda x: 'Yes' if safe_bool_attrition(pd.Series([x])).iloc[0]==1 else 'No')
        top_roles = tmp[jobrole_col].value_counts().nlargest(6).index.tolist()
        tmp2 = tmp[tmp[jobrole_col].isin(top_roles)]
        fig, ax = plt.subplots(figsize=(10,5))
        sns.violinplot(data=tmp2, x=jobrole_col, y=satisfaction_col, hue='_attr_label', split=True, inner='quartile', ax=ax)
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)
    else:
        st.info("Job role or satisfaction missing.")

with tabs[1]:
    st.header("Modeling")
    X, y, le = preprocess(df_filtered, target_col)
    if X.shape[0] < 10:
        st.warning("Not enough rows to train.")
    else:
        test_size = st.slider("Test set size (%)", 10, 40, 20)
        run = st.button("Train models (cv=5)")
        if run:
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size/100.0, stratify=y, random_state=42)
            models = {
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
                "Gradient Boosting": GradientBoostingClassifier(random_state=42)
            }
            results = {}
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for name, model in models.items():
                model.fit(X_train, y_train)
                metrics = compute_metrics(model, X_test, y_test)
                try:
                    cv_acc = cross_val_score(model, X, y, cv=cv, scoring='accuracy')
                    cv_auc = cross_val_score(model, X, y, cv=cv, scoring='roc_auc')
                except Exception:
                    cv_acc = None; cv_auc = None
                results[name] = {"model":model, "metrics":metrics, "cv_acc":cv_acc, "cv_auc":cv_auc}
            st.session_state['trained_results'] = results

            st.subheader("Confusion matrices")
            for name,r in results.items():
                fig, ax = plt.subplots(figsize=(4,3))
                sns.heatmap(r['metrics']['cm'], annot=True, fmt='d', cmap='Blues', ax=ax)
                ax.set_title(name); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
                st.pyplot(fig)

            rows = []
            for name,r in results.items():
                m = r['metrics']
                rows.append([name, round(accuracy_score(y_train, r['model'].predict(X_train)),4),
                             round(m['precision'],4), round(m['recall'],4), round(m['f1'],4),
                             round(m['auc'] if m['auc'] is not None else np.nan,4)])
            summary_df = pd.DataFrame(rows, columns=["Model","Train Accuracy","Precision (test)","Recall (test)","F1 (test)","AUC (test)"]).set_index("Model")
            st.dataframe(summary_df)

            st.subheader("ROC curve")
            fig, ax = plt.subplots(figsize=(8,6))
            colors = {"Decision Tree":"tab:blue", "Random Forest":"tab:green", "Gradient Boosting":"tab:red"}
            for name,r in results.items():
                model = r['model']
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(X_test)[:,1]
                    fpr, tpr, _ = roc_curve(y_test, probs)
                    ax.plot(fpr, tpr, color=colors[name], label=f"{name} (AUC={auc(fpr,tpr):.3f})", lw=2)
            ax.plot([0,1],[0,1], linestyle='--', color='gray'); ax.set_xlabel("FPR"); ax.set_ylabel("TPR"); ax.legend()
            st.pyplot(fig)

            st.subheader("Feature importances")
            for name,r in results.items():
                model = r['model']
                if hasattr(model, "feature_importances_"):
                    fi = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False).head(15)
                    fig, ax = plt.subplots(figsize=(6, max(3, len(fi)*0.35)))
                    fi.sort_values().plot(kind='barh', ax=ax); ax.set_title(name)
                    st.pyplot(fig)

with tabs[2]:
    st.header("Predict & Download")
    if 'trained_results' not in st.session_state:
        st.info("Train models in Modeling tab first.")
    uploaded_new = st.file_uploader("Upload new dataset (CSV) to predict", type=['csv'], key="predict_new")
    if uploaded_new is not None and 'trained_results' in st.session_state:
        new_df = pd.read_csv(uploaded_new)
        st.dataframe(new_df.head())
        if st.button("Predict uploaded dataset"):
            trained = st.session_state['trained_results']
            X_ref, y_ref, le_ref = preprocess(df_filtered, target_col)
            X_new = new_df.copy()
            for c in X_new.columns:
                if X_new[c].dtype.kind in 'biufc':
                    X_new[c] = X_new[c].fillna(X_new[c].median())
                else:
                    X_new[c] = X_new[c].fillna('Missing')
            X_new = pd.get_dummies(X_new, drop_first=True)
            X_new_aligned = align_new_data(X_ref, X_new)
            for name,r in trained.items():
                try:
                    preds = r['model'].predict(X_new_aligned)
                    new_df[f"pred_{name}"] = preds
                except Exception as e:
                    st.error(f"Prediction failed for {name}: {e}")
            st.dataframe(new_df.head())
            csv = new_df.to_csv(index=False)
            st.download_button("Download predictions CSV", csv, file_name="predictions_with_attrition.csv", mime="text/csv")
