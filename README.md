# Load dataset
def load_data(uploaded_file):
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip()  # Remove leading/trailing spaces
    df.columns = df.columns.str.replace('\n', '')  # Clean newline characters
    df.columns = df.columns.str.replace('\r', '')  # Clean carriage returns
    df.columns = df.columns.str.replace(' ', '')  # Remove spaces within names for safety
    df.columns = df.columns.str.lower()  # Convert to lowercase for consistency
    
    # Find the attrition column automatically
    possible_labels = ['attrition', 'employeeattrition', 'employee_attrition']
    target_col = None
    for col in df.columns:
        if col.lower() in possible_labels:
            target_col = col
            break
    
    if target_col is None:
        st.error("❌ Could not find an 'Attrition' column. Please check your CSV file and ensure it includes this column.")
        st.stop()

    return df, target_col
