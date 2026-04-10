# task3_sentiment_analysis.py

import os
import pandas as pd
from textblob import TextBlob

# -----------------------------
# ✅ Set working directory
# -----------------------------
print("Current working directory:", os.getcwd())

# -----------------------------
# ✅ Load the dataset
# -----------------------------
data_path = os.path.join("datasets", "tweets.csv")
if not os.path.exists(data_path):
    raise FileNotFoundError(f"Dataset not found at {data_path}. Please place your CSV in 'datasets/' folder.")

df = pd.read_csv(data_path)

# -----------------------------
# ✅ Ensure correct column
# -----------------------------
if 'text' not in df.columns:
    raise ValueError("Dataset must have a column named 'text' containing the sentences/tweets.")

# -----------------------------
# ✅ Sentiment analysis function
# -----------------------------
def analyze_sentiment(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0:
        return "Positive"
    elif polarity < 0:
        return "Negative"
    else:
        return "Neutral"

# -----------------------------
# ✅ Apply sentiment analysis
# -----------------------------
df['Sentiment'] = df['text'].apply(analyze_sentiment)

# -----------------------------
# ✅ Display results
# -----------------------------
print("\nSentiment Analysis Results:")
print(df)

# -----------------------------
# ✅ Optional: Save results
# -----------------------------
output_path = os.path.join("outputs", "tweets_sentiment.csv")
os.makedirs("outputs", exist_ok=True)
df.to_csv(output_path, index=False)
print(f"\nResults saved to: {output_path}")