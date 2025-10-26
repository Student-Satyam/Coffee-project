# ===============================================
# ☕ Coffee Shop Clustering Dashboard
# Using Saved KMeans Model and Scaler
# ===============================================

import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import joblib

# -------------------------------
# 1️⃣ Upload CSV
# -------------------------------
uploaded_file = st.file_uploader("Upload your Coffee Sales CSV", type="csv")

if uploaded_file is not None:
    # Read CSV
    df = pd.read_csv(uploaded_file)
    st.write("Data Loaded Successfully!")
    st.dataframe(df.head())

    # -------------------------------
    # 2️⃣ Clean and Process Data
    # -------------------------------
    df.columns = df.columns.str.strip()
    df['datetime'] = pd.to_datetime(
        df['Date'].astype(str) + ' ' + df['Time'].astype(str),
        errors='coerce'
    )
    df = df.dropna(subset=['datetime'])
    
    df['hour'] = df['datetime'].dt.hour
    df['weekday'] = df['datetime'].dt.day_name()
    df['money'] = df['money']

    # -------------------------------
    # 3️⃣ Load Saved KMeans and Scaler
    # -------------------------------
    kmeans = joblib.load('kmeans_modelll.pkl')
    scaler = joblib.load('scalerrr.pkl')

    # -------------------------------
    # 4️⃣ Prepare Data and Predict Clusters
    # -------------------------------
    X = df[['hour', 'money']].dropna()
    X_scaled = scaler.transform(X)
    df.loc[X.index, 'cluster'] = kmeans.predict(X_scaled)

    # -------------------------------
    # 5️⃣ Sidebar Filter by Weekday
    # -------------------------------
    selected_day = st.sidebar.selectbox(
        "Select Weekday",
        sorted(df['weekday'].unique())
    )
    filtered = df[df['weekday'] == selected_day]

    # -------------------------------
    # 6️⃣ Average Money Spent by Hour
    # -------------------------------
    st.subheader(f"Average Money Spent by Hour on {selected_day}")
    hourly_sales = filtered.groupby('hour')['money'].mean()
    st.bar_chart(hourly_sales)

    # -------------------------------
    # 7️⃣ Total Sales by Weekday
    # -------------------------------
    st.subheader("Total Sales by Weekday")
    weekday_sales = df.groupby('weekday')['money'].sum()
    weekday_sales = weekday_sales.reindex(
        ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']
    )
    st.bar_chart(weekday_sales)

    # -------------------------------
    # 8️⃣ Cluster Scatter Plot
    # -------------------------------
    st.subheader("Customer Purchase Clusters")
    fig, ax = plt.subplots()
    ax.scatter(X['hour'], X['money'], c=df.loc[X.index, 'cluster'], cmap='viridis')
    ax.set_xlabel('Hour of Day')
    ax.set_ylabel('Money Spent')
    ax.set_title('KMeans Clusters')
    st.pyplot(fig)

    # -------------------------------
    # 9️⃣ Cluster Summary Table
    # -------------------------------
    st.subheader("Cluster Summary")
    cluster_summary = df.groupby('cluster')['money'].agg(['count','mean'])
    st.dataframe(cluster_summary)
