import email
import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

from database.fetch import fetch_candidates
import unicodedata

# Stopwords
stop_words = set(stopwords.words('english'))
def normalize_text(text):

    return unicodedata.normalize(
        "NFKD",
        text
    )
# Lemmatizer
lemmatizer = WordNetLemmatizer()
def preprocess_text(texts):
    processed_text = []
    for text in texts:

        # Lowercase
        text = text.lower()
        # Remove punctuation/numbers
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        # Tokenization
        words = text.split()
        cleaned_words = []
        # Remove stopwords
        for word in words:
            if word not in stop_words:
                # Lemmatization
                lemma = lemmatizer.lemmatize(word)
                cleaned_words.append(lemma)
        # Convert list → sentence
        cleaned_text = ' '.join(cleaned_words)
        processed_text.append(cleaned_text)
    return processed_text