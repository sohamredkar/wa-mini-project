import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# Page config
st.set_page_config(page_title="AI User Analytics", layout="wide")

# Load model
kmeans = joblib.load('output/kmeans_model.pkl')
scaler = joblib.load('output/scaler.pkl')
data = pd.read_csv('output/clustered_data.csv')

# Title
st.title("AI-Based User Activity Pattern Recognition System")

# Tabs
tab1, tab2, tab3 = st.tabs(["Predict Engagement", "Dataset Insights", "AI Optimizer"])

# ==============================
# 🔹 TAB 1: PREDICTION
# ==============================
with tab1:
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("User Parameters")

        session_duration = st.slider("Session Duration", 0.0, 15.0, 5.0)
        page_views = st.slider("Page Views", 0, 10, 3)
        bounce_rate = st.slider("Bounce Rate", 0.0, 1.0, 0.3)
        previous_visits = st.slider("Previous Visits", 0, 10, 2)

        predict = st.button("Predict Engagement 🚀")

    with col2:
        st.subheader("Prediction Result")

        if predict:
            new_user = pd.DataFrame([[session_duration, page_views, bounce_rate, previous_visits]],
                columns=['Session Duration', 'Page Views', 'Bounce Rate', 'Previous Visits'])

            scaled = scaler.transform(new_user)
            cluster = kmeans.predict(scaled)[0]

            if cluster == 1:
                st.success("🔥 High Engagement User")
                st.progress(90)
            elif cluster == 2:
                st.warning("⚠️ Low Retention User")
                st.progress(40)
            else:
                st.info("👍 Regular User")
                st.progress(65)

# ==============================
# 🔹 TAB 2: DATASET INSIGHTS
# ==============================
with tab2:
    st.subheader("Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Users", len(data))
    col2.metric("Avg Session", round(data["Session Duration"].mean(), 2))
    col3.metric("Avg Bounce", round(data["Bounce Rate"].mean(), 2))
    col4.metric("Avg Page Views", round(data["Page Views"].mean(), 2))

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Engagement by Cluster")
        cluster_counts = data["Cluster"].value_counts()
        st.bar_chart(cluster_counts)

    with col2:
        st.subheader("Bounce Rate Distribution")
        st.line_chart(data["Bounce Rate"])

    st.markdown("---")

    st.subheader("AI Insights")

    st.info("Users with low bounce rates tend to have higher engagement.")
    st.info("Higher session duration strongly correlates with user retention.")
    st.info("Frequent visitors are more likely to be high-value users.")

# ==============================
# 🔹 TAB 3: AI OPTIMIZER
# ==============================
with tab3:
    st.subheader("AI Content Optimizer")

    idea = st.text_area("Describe your user behavior scenario")

    col1, col2 = st.columns(2)

    with col1:
        platform = st.selectbox("Platform", ["Website", "Mobile", "E-commerce"])
    with col2:
        goal = st.selectbox("Goal", ["Increase Engagement", "Reduce Bounce Rate", "Improve Retention"])

    if st.button("Optimize with AI ✨"):

        st.subheader("AI Recommendations")

        if goal == "Increase Engagement":
            st.success("Increase session duration by improving UI/UX and content quality.")
            st.write("Add interactive elements and personalized recommendations.")

        elif goal == "Reduce Bounce Rate":
            st.warning("Improve landing page speed and relevance.")
            st.write("Optimize content layout and reduce loading time.")

        else:
            st.info("Encourage repeat visits through notifications and offers.")
            st.write("Implement loyalty programs and user retention strategies.")