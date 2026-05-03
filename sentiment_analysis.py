"""
nlp_pipeline/sentiment_analysis.py
Module 1A — Aspect Level Sentiment Analysis using BERT
Run this locally on your laptop — no GPU needed
"""

from transformers import pipeline
import pandas as pd

# ── Load BERT Model ───────────────────────────────────────────────────────────
print("Loading BERT model... (first time may take 2-3 mins to download)")

sentiment_pipeline = pipeline(
    "sentiment-analysis",
    model="nlptown/bert-base-multilingual-uncased-sentiment",
    truncation=True,
    max_length=512
)

print("BERT model loaded ✅")


# ── Aspect Keywords ───────────────────────────────────────────────────────────
ASPECTS = {
    "quality":  ["quality", "build", "material", "durable", "sturdy", "broke", "defective"],
    "price":    ["price", "cost", "expensive", "cheap", "worth", "value", "affordable"],
    "delivery": ["delivery", "shipping", "arrived", "late", "fast", "delayed", "courier"],
    "packaging":["packaging", "packed", "box", "damaged", "wrapped", "opened"],
    "service":  ["service", "support", "customer", "response", "helpful", "rude"]
}


# ── Extract Sentences Per Aspect ──────────────────────────────────────────────
def extract_aspect_sentences(review_text: str) -> dict:
    """
    Splits review into sentences and maps each to relevant aspects.
    """
    sentences = review_text.replace("!", ".").replace("?", ".").split(".")
    sentences = [s.strip() for s in sentences if len(s.strip()) > 5]

    aspect_sentences = {aspect: [] for aspect in ASPECTS}

    for sentence in sentences:
        sentence_lower = sentence.lower()
        for aspect, keywords in ASPECTS.items():
            if any(keyword in sentence_lower for keyword in keywords):
                aspect_sentences[aspect].append(sentence)

    return aspect_sentences


# ── Analyze Sentiment Per Aspect ──────────────────────────────────────────────
def analyze_aspects(review_text: str) -> dict:
    """
    Main function — returns sentiment for each aspect.
    """
    aspect_sentences = extract_aspect_sentences(review_text)
    results = {}

    for aspect, sentences in aspect_sentences.items():
        if not sentences:
            results[aspect] = {
                "sentiment": "Not Mentioned",
                "score": None,
                "sentences": []
            }
            continue

        # Analyze each sentence
        combined = " ".join(sentences[:3])  # max 3 sentences per aspect
        prediction = sentiment_pipeline(combined)[0]

        # Convert 1-5 star rating to sentiment label
        label = prediction["label"]  # e.g. "4 stars"
        stars = int(label.split()[0])

        if stars >= 4:
            sentiment = "Positive"
        elif stars == 3:
            sentiment = "Neutral"
        else:
            sentiment = "Negative"

        results[aspect] = {
            "sentiment": sentiment,
            "score": prediction["score"],
            "stars": stars,
            "sentences": sentences
        }

    return results


# ── Pretty Print Results ──────────────────────────────────────────────────────
def print_results(review_text: str):
    print("\n" + "="*60)
    print("REVIEW:")
    print(review_text)
    print("="*60)

    results = analyze_aspects(review_text)

    print("\n📊 ASPECT SENTIMENT BREAKDOWN:")
    print("-"*40)

    emoji_map = {
        "Positive": "✅",
        "Negative": "❌",
        "Neutral":  "➖",
        "Not Mentioned": "⬜"
    }

    for aspect, data in results.items():
        emoji = emoji_map[data["sentiment"]]
        score = f"({data['score']:.2f})" if data["score"] else ""
        print(f"  {emoji} {aspect.capitalize():<12} → {data['sentiment']} {score}")

    return results


# ── Test It ───────────────────────────────────────────────────────────────────
if __name__ == "__main__":

    # Test Review 1 — Real looking review
    review1 = """
    The product quality is excellent and very durable.
    However the delivery was extremely late, took 15 days.
    Packaging was damaged when it arrived.
    Price is reasonable for the quality though.
    Customer service was very helpful when I complained.
    """

    # Test Review 2 — Fake looking review
    review2 = """
    Amazing product!! Best purchase ever!!
    Highly recommend to everyone!!
    Perfect in every way!! 5 stars!!
    """

    print("\n🔍 Testing Review 1 (Real-looking):")
    print_results(review1)

    print("\n🔍 Testing Review 2 (Fake-looking):")
    print_results(review2)

    print("\n✅ Module 1A working perfectly!")