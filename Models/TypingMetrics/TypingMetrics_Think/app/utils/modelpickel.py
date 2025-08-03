from sentence_transformers import SentenceTransformer
import pickle

model = SentenceTransformer('all-MiniLM-L6-v2')
with open("stylometry_model.pkl", "wb") as f:
    pickle.dump(model, f)
print("✅ Stylometry model saved as stylometry_model.pkl")