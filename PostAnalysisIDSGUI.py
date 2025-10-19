import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Intrusion Data Dashboard", layout="wide")

# Load the Excel file
st.title("📊 Behavioral Intrusion Detection - Data Dashboard")

uploaded_file = st.file_uploader("Upload the intrusion_data.xlsx file", type=["xlsx"])
if uploaded_file is not None:
    df = pd.read_excel(uploaded_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values(by='timestamp')

    st.sidebar.header("📌 Select Features to Display")

    # Feature selection
    numeric_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    default_cols = ['keystrokes', 'mouse_clicks', 'mouse_distance', 'cpu_usage', 'ram_usage']
    selected_features = st.sidebar.multiselect("Select numeric features", numeric_cols, default=default_cols)

    if selected_features:
        # Plot each selected feature over time
        st.subheader("📈 Feature Trends Over Time")
        fig, ax = plt.subplots(figsize=(15, 5))
        for col in selected_features:
            ax.plot(df['timestamp'], df[col], label=col)
        ax.set_xlabel("Timestamp")
        ax.set_ylabel("Value")
        ax.legend()
        st.pyplot(fig)

        st.subheader("🧮 Statistical Summary")
        st.dataframe(df[selected_features].describe())

        st.subheader("🗃️ Recent Data Preview")
        st.dataframe(df.tail(10))

    else:
        st.warning("Please select at least one feature from the sidebar.")
