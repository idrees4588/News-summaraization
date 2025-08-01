import streamlit as st
import joblib
import spacy
from collections import Counter
import os
import re
import string
import unicodedata

# Ensure spaCy model is available
try:
    nlp = spacy.load('en_core_web_sm')
except:
    from spacy.cli import download
    download('en_core_web_sm')
    nlp = spacy.load('en_core_web_sm')

# Preprocessing function (same as training)
def preprocess_text(text):
    text = text.lower()
    text = unicodedata.normalize('NFKD', text)
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    doc = nlp(text)
    tokens = [token.lemma_ for token in doc if not token.is_stop and not token.is_punct and len(token) > 2]
    return ' '.join(tokens)

# Load model and vectorizer
@st.cache_resource
def load_model():
    model = joblib.load('news_classifier_model.joblib')
    vectorizer = joblib.load('tfidf_vectorizer.joblib')
    return model, vectorizer

model, vectorizer = load_model()

def summarize_text(text, num_sentences=3):
    doc = nlp(text)
    sentences = [sent.text for sent in doc.sents]
    words = [token.lemma_.lower() for token in doc if not token.is_stop and not token.is_punct]
    word_freq = Counter(words)
    sentence_scores = []
    for sent in sentences:
        sent_doc = nlp(sent)
        score = sum(word_freq.get(token.lemma_.lower(), 0) for token in sent_doc if not token.is_stop and not token.is_punct)
        sentence_scores.append((score, sent))
    top_sentences = [sent for score, sent in sorted(sentence_scores, reverse=True)[:num_sentences]]
    summary = ' '.join(top_sentences)
    return summary

st.title('News Category Predictor & Summarizer')
st.write('Enter a news article below. The app will predict its category and generate a summary.')

user_input = st.text_area('Paste your news article here:', height=300)

if st.button('Predict & Summarize'):
    if user_input.strip() == '':
        st.warning('Please enter some news text.')
    else:
        # Preprocess user input before prediction
        cleaned_news = preprocess_text(user_input)
        X_vec = vectorizer.transform([cleaned_news])
        pred_category = model.predict(X_vec)[0]
        # Summarize (original text for better summary)
        summary = summarize_text(user_input, num_sentences=3)
        st.success(f'Predicted Category: {pred_category}')
        st.subheader('Summary:')
        st.write(summary)
        st.markdown(f'**This news belongs to the _{pred_category}_ category.**') 