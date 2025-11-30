import streamlit as st
import pandas as pd
import joblib, json, os

st.set_page_config(page_title='🩺 Thyroid Prediction App', layout='centered')
st.title('🩺 Thyroid Condition Prediction')

MODEL_FILE = 'thyroid_model.pkl'
FEATURE_FILE = 'feature_columns.json'

# Load model
model, feature_cols = None, None
if os.path.exists(MODEL_FILE):
    model = joblib.load(MODEL_FILE)
    st.success('✅ Model loaded successfully')
else:
    st.error('❌ Model file not found')

# Load feature list
if os.path.exists(FEATURE_FILE):
    with open(FEATURE_FILE, 'r') as f:
        feature_cols = json.load(f)
else:
    st.error('❌ Feature list not found')

st.header('Enter Patient Details')

if feature_cols is not None:
    col1, col2 = st.columns(2)
    inputs = {}
    for i, col in enumerate(feature_cols):
        # simple numeric input for each feature; adjust defaults as needed
        default_val = 0.0
        container = col1 if i % 2 == 0 else col2
        inputs[col] = container.number_input(col, value=float(default_val))

    input_df = pd.DataFrame([inputs])

    st.subheader('Input Preview')
    st.dataframe(input_df)

    if st.button('🔍 Predict'):
        if model is None:
            st.error('Model not loaded.')
        else:
            X_pred = input_df[feature_cols]
            pred = model.predict(X_pred)[0]

            st.success(f'🧬 Predicted class: {pred}')
else:
    st.info('Please ensure feature_columns.json is present.')
