import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
#import seaborn as sns

# Page configuration
st.set_page_config(
    page_title="Smart Agriculture Yield Prediction Dashboard",
    page_icon="🌾",
    layout="wide"
)

# Load dataset
df = pd.read_csv("crop_yield.csv")

# Load model
with open("model.pkl1", "rb") as f:
    model = pickle.load(f)

# Sidebar
st.sidebar.title("🌾 Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Home",
        "Problem Statement",
        "SMART Objectives",
        "Dataset Overview",
        "Visualizations",
        "Yield Prediction",
        "Model Evaluation",
        "Ethics & Bias",
        "About Project"
    ]
)

# HOME
if page == "Home":

    st.title("🌾 Smart Agriculture Yield Prediction Dashboard")

    st.image(
        "https://images.unsplash.com/photo-1500937386664-56d1dfef3854",
        use_container_width=True
    )

    st.markdown("""
    ### Welcome

    This dashboard predicts crop yield using Machine Learning based on:

    - Crop Type
    - Rainfall
    - Temperature

    The project helps support data-driven agricultural planning.
    """)

# PROBLEM STATEMENT
elif page == "Problem Statement":

    st.title("📌 Problem Statement")

    st.write("""
     Agriculture is one of the most important sectors for food production and economic development.
     Crop yield is influenced by several environmental factors such as rainfall, temperature, and 
     crop type. Farmers often face challenges in estimating crop productivity due to changing weather 
     conditions and a lack of data-driven decision-making tools.
     Inaccurate yield predictions can lead to inefficient resource utilization, financial losses, 
     and reduced agricultural productivity. Therefore, there is a need for an intelligent system that 
     can analyze agricultural data and provide reliable crop yield predictions.
     This project aims to develop a Machine Learning-based Smart Agriculture Yield Prediction System
     that predicts crop yield using factors such as crop type, rainfall, and temperature. 
     The system helps support informed agricultural planning and promotes smart farming practices.        

    Agricultural productivity is influenced by climatic conditions.
    Farmers often face uncertainty regarding expected crop yield.

    This project uses Machine Learning to predict crop yield
    based on rainfall, temperature and crop type.
    """)

# SMART OBJECTIVES
elif page == "SMART Objectives":

    st.title("🎯 SMART Objectives")

    smart_df = pd.DataFrame({
        "SMART": [
            "Specific",
            "Measurable",
            "Achievable",
            "Relevant",
            "Time-Bound"
        ],
        "Description": [
            "Predict crop yield",
            "Evaluate using R² Score",
            "Build ML dashboard",
            "Supports smart farming",
            "Complete within project timeline"
        ]
     })

    st.table(smart_df)

# DATASET OVERVIEW
elif page == "Dataset Overview":

    st.title("📊 Dataset Overview")

    st.subheader("Dataset Preview")
    st.dataframe(df.head())

    st.subheader("Shape")
    st.write(df.shape)

    st.subheader("Columns")
    st.write(df.columns.tolist())

    st.subheader("Statistics")
    st.dataframe(df.describe())

# VISUALIZATIONS
elif page == "Visualizations":

    st.title("📈 Data Visualizations")

    st.subheader("Yield Distribution")
    fig, ax = plt.subplots()
    ax.hist(df["Yield_tons_per_hectare"], bins=15)
    ax.set_title("Yield Distribution")

    st.pyplot(fig)

    st.subheader("Rainfall vs Yield")

    fig2, ax2 = plt.subplots()
    ax2.scatter(
        df["Rainfall_mm"],
        df["Yield_tons_per_hectare"]
    )

    ax2.set_xlabel("Rainfall")
    ax2.set_ylabel("Yield")

    st.pyplot(fig2)

    st.subheader("Temperature vs Yield")

    fig3, ax3 = plt.subplots()

    ax3.scatter(
        df["Temperature_Celsius"],
        df["Yield_tons_per_hectare"]
    )

    ax3.set_xlabel("Temperature")
    ax3.set_ylabel("Yield")

    st.pyplot(fig3)

    st.subheader("Crop Distribution")

    crop_count = df['Crop'].value_counts()

    fig4, ax4 = plt.subplots()

    ax4.pie(
    crop_count,
    labels=crop_count.index,
    autopct='%1.1f%%'
    )

    st.pyplot(fig4)

# YIELD PREDICTION
elif page == "Yield Prediction":

    import pickle

    with open("crop_encoder.pkl", "rb") as f:
           crop_encoder = pickle.load(f)

    st.title("🌾 Crop Yield Prediction")

    st.write("Enter agricultural parameters")

    # Select crop from dropdown
    crop_name = st.selectbox(
        "Select Crop",
        crop_encoder.classes_
    )

    rainfall = st.number_input(
        "Rainfall (mm)",
        min_value=0.0,
        value=100.0
    )

    temperature = st.number_input(
        "Temperature (°C)",
        min_value=0.0,
        value=25.0
    )

    if st.button("Predict Yield"):

        # Encode selected crop
        crop_encoded = crop_encoder.transform(
            [crop_name]
        )[0]

        # Create input dataframe
        input_data = pd.DataFrame(
            [[
                crop_encoded,
                rainfall,
                temperature
            ]],
            columns=[
                "Crop",
                "Rainfall_mm",
                "Temperature_Celsius"
            ]
        )

        # Prediction
        prediction = model.predict(input_data)

        st.success(
            f"Predicted Yield: {prediction[0]:.2f} tons/hectare"
        )

        # Simple interpretation
        if prediction[0] >= 8:
            st.info(
                "High expected yield under the given conditions."
            )

        elif prediction[0] >= 5:
            st.info(
                "Moderate expected yield."
            )

        else:
            st.warning(
                "Low expected yield. Conditions may not be optimal."
            )

# MODEL EVALUATION
elif page == "Model Evaluation":

    st.title("🤖 Model Evaluation")

    st.write("""
    Model Used:
    Random Forest Regressor
    """)

    st.write("""
    Evaluation metrics used:

    - R² Score
    - MAE
    - MSE
    - RMSE
    """)

    st.metric("r2_score:","0.5501585152296595")
    st.metric("mean_absolute_error:","0.9300106093505497")
    st.metric("mean_squared_error:","1.2968690575688047")
    st.metric("root_mean_squared_error:","1.1388015883237979")
    st.subheader("Metric Explanation")

    st.write("""
    **R² Score:** Measures how well the model explains crop yield variation.

    **MAE:** Average prediction error.

    **MSE:** Average squared prediction error.

    **RMSE:** Error expressed in the same unit as crop yield.
    """)

# ETHICS & BIAS
elif page == "Ethics & Bias":

    st.title("⚖️ Ethics & Bias")

    st.write("""
    Ethical Considerations:

    - Predictions depend on dataset quality.
    - Different regions may have different conditions.
    - Model should assist farmers, not replace experts.
    - Climate changes may affect future accuracy.
    """)

# ABOUT PROJECT
elif page == "About Project":

    st.title("📘 About Project")

    st.write("""
    Smart Agriculture Yield Prediction Dashboard

    Technologies Used:

    - Python
    - Pandas
    - Scikit-Learn
    - Random Forest Regressor
    - Streamlit
    - Matplotlib

    Developed as an AI and Machine Learning project.
    """)