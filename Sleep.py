import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

# -------------------------------
# Page setup
# -------------------------------
st.set_page_config(page_title="Sleep Quality Predictor", page_icon="💤", layout="centered")

st.title("💤 Sleep Quality Predictor")
st.write("### Predict your sleep quality and get lifestyle tips 🌙")

# -------------------------------
# Create and train model
# -------------------------------
data = {
    "Sleep Duration": [5, 6, 7, 8, 4, 9, 6.5, 7.5, 5.5, 8.5],
    "Physical Activity Level": [20, 35, 45, 60, 15, 70, 40, 55, 25, 65],
    "Stress Level": [8, 6, 5, 3, 9, 2, 5, 4, 7, 3],
    "Caffeine Intake": [3, 2, 1, 0, 4, 0, 1, 1, 2, 0],
    "Sleep Quality": ["Poor", "Average", "Good", "Good", "Poor", "Excellent", "Average", "Good", "Average", "Excellent"]
}

df = pd.DataFrame(data)

le = LabelEncoder()
df["Sleep Quality Encoded"] = le.fit_transform(df["Sleep Quality"])

X = df[["Sleep Duration", "Physical Activity Level", "Stress Level", "Caffeine Intake"]]
y = df["Sleep Quality Encoded"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# -------------------------------
# User inputs
# -------------------------------
sleep_duration = st.number_input("😴 Sleep Duration (in hours)", min_value=0.0, max_value=12.0, value=7.0, step=0.5)
physical_activity = st.number_input("🏋️‍♀️ Physical Activity (minutes per day)", min_value=0, max_value=300, value=30, step=5)
stress_level = st.slider("😟 Stress Level (1 = Low, 10 = High)", 1, 10, 5)
caffeine_intake = st.number_input("☕ Caffeine Intake (cups per day)", min_value=0, max_value=10, value=1)

# -------------------------------
# Prediction and sound logic
# -------------------------------
if st.button("🔮 Predict Sleep Quality"):
    user_input = np.array([[sleep_duration, physical_activity, stress_level, caffeine_intake]])
    prediction = model.predict(user_input)
    quality = le.inverse_transform(prediction)[0]

    # Play different sounds depending on quality
    
    # -------------------------------
    # Display prediction
    # -------------------------------
    st.success(f"💤 Your predicted sleep quality is: **{quality}**")

    if quality == "Poor":
        st.warning("💡 Tip: Try reducing caffeine and stress, and increase your physical activity.")
    elif quality == "Average":
        st.info("💡 Tip: Maintain your current routine, but aim for more consistent sleep.")
    elif quality == "Good":
        st.success("🌟 Great job! Maintain your healthy habits.")
    else:
        st.balloons()
        st.success("💤 Excellent! You have a very healthy sleep pattern!")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Developed by Jothika 💖 | Streamlit + Machine Learning + Alert Sound System 🎵")
 