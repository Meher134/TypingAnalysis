import pickle
import re

with open("Keyword_models.pkl", "rb") as f:
    models = pickle.load(f)

kw_model = models["kw_model"]
cross_model = models["cross_model"]

def preprocess(text):
    text = text.lower()
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_topics(text, top_n=3):
    keywords = kw_model.extract_keywords(
        preprocess(text),
        keyphrase_ngram_range=(1, 2),
        stop_words='english',
        top_n=top_n
    )
    return [kw[0] for kw in keywords]

def topics_are_similar(lecture_topics, essay_topics):
    return any(lt in et or et in lt for lt in lecture_topics for et in essay_topics)

def compute_similarity(lecture_text, essay_text):
    return cross_model.predict([
        (preprocess(lecture_text), preprocess(essay_text))
    ])[0]

if __name__ == "__main__":
    lecture_text = "A DBMS is a system that allows users to create, modify, and query databases..."
    student_essay = "Financial engineering is a crucial aspect of modern business operations..."

    lecture_topics = extract_topics(lecture_text)
    essay_topics = extract_topics(student_essay)

    print("📘 Lecture Topics:", lecture_topics)
    print("📝 Essay Topics:", essay_topics)

    if topics_are_similar(lecture_topics, essay_topics):
        score = compute_similarity(lecture_text, student_essay)
        print(f"📊 Semantic Similarity Score: {score:.2f}")
    else:
        print("🚫 Topics do not match. Skipping semantic similarity.")
