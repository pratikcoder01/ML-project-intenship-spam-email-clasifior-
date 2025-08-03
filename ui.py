import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
import os

# Download NLTK data if not already downloaded
nltk_data_dir = os.path.join(os.path.expanduser("~"), "nltk_data")
if not os.path.exists(nltk_data_dir):
    nltk.download('punkt')
    nltk.download('stopwords')

ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    tokens = nltk.word_tokenize(text)
    filtered = [t for t in tokens if t.isalpha()]
    filtered = [t for t in filtered if t not in stopwords.words('english') and t not in string.punctuation]
    stemmed = [ps.stem(t) for t in filtered]
    return " ".join(stemmed)

# Load model and vectorizer
try:
    with open('models/model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('models/vectorizer.pkl', 'rb') as f:
        tfidf = pickle.load(f)
except FileNotFoundError:
    st.error("Model or Vectorizer not found. Please ensure they are in the correct 'models' directory.")
    st.stop()

# Streamlit UI
st.set_page_config(page_title="Spam Classifier", layout="centered")
st.title("📧 Email/SMS Spam Classifier")

# Increased height of text box
input_sms = st.text_area("Enter your message:", height=300)

if st.button("Predict"):
    if not input_sms.strip():
        st.warning("⚠️ Please enter a message to classify.")
    else:
        transformed_sms = transform_text(input_sms)
        vector_input = tfidf.transform([transformed_sms])
        result = model.predict(vector_input)[0]

        st.subheader("🧠 Prediction:")
        if result == 1:
            st.error("🚫 Spam")
        else:
            st.success("✅ Not Spam")
