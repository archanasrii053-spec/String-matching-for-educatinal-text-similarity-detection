# text_similarity.py
# String Matching for Educational Text Similarity Detection

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Optional: Install python-Levenshtein using pip install python-Levenshtein
import Levenshtein

# Function to calculate cosine similarity between two texts
def cosine_similarity_score(text1, text2):
    vectorizer = TfidfVectorizer().fit_transform([text1, text2])
    vectors = vectorizer.toarray()
    cos_sim = cosine_similarity(vectors)
    return round(cos_sim[0][1] * 100, 2)  # percentage

# Function to calculate Levenshtein similarity between two texts
def levenshtein_similarity(text1, text2):
    distance = Levenshtein.distance(text1, text2)
    max_len = max(len(text1), len(text2))
    similarity = (1 - distance / max_len) * 100
    return round(similarity, 2)

# Main function
if __name__ == "__main__":
    text1 = input("Enter first text: ")
    text2 = input("Enter second text: ")

    cosine_score = cosine_similarity_score(text1, text2)
    levenshtein_score = levenshtein_similarity(text1, text2)

    print("\n--- Text Similarity Results ---")
    print(f"Cosine Similarity: {cosine_score}%")
    print(f"Levenshtein Similarity: {levenshtein_score}%")

    avg_score = np.mean([cosine_score, levenshtein_score])
    print(f"Average Similarity: {round(avg_score, 2)}%")
