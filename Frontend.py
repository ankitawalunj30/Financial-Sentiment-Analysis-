import streamlit as st
import joblib
import numpy as np
from Clean import clean_text  

# Load model and vectorizer
count = joblib.load("count.joblib")
model = joblib.load("model.joblib")

# Page configuration
st.set_page_config(page_title="Finance Sentiment Analysis", page_icon="💹", layout="wide")

# Title
st.title("💹 Finance Sentiment Analysis")
st.markdown(
    """
    This app uses **Machine Learning** to analyze the sentiment of financial text.  
    Enter financial news, tweets, or statements, and get predictions:  
    - 🟢 Positive  
    - 🔴 Negative  
    - ⚪ Neutral  
    """
)

# Sidebar
st.sidebar.header("About the Project")
st.sidebar.info(
    """
    📊 **Finance Sentiment Analysis** helps in understanding  
    how people feel about financial markets, stocks, or companies.  
    
    Built with:  
    - Streamlit  
    - Scikit-learn  
    - NLP Preprocessing
    """
)

# Input text
st.subheader("Enter text for analysis:")
text = st.text_area("Type or paste your financial text here...", height=150)

if st.button("🔍 Analyze Sentiment"):
    if text.strip() == "":
        st.warning("⚠️ Please enter some text before analyzing.")
    else:
        # Preprocess and predict
        a = clean_text(text)
        b = count.transform([a]).todense()
        answer = model.predict(np.array(b))[0]

        # Display result with colors
        st.subheader("📌 Sentiment Result")
        if answer == 1:
            st.success("⚪ The sentiment is **Neutral**")
        elif answer == 2:
            st.success("🟢 The sentiment is **Positive**")
        else:
            st.error("🔴 The sentiment is **Negative**")

# Footer
st.markdown("---")
st.markdown("✅ Developed by [Your Name] | Powered by Streamlit")
