import pickle
from keybert import KeyBERT
from sentence_transformers import CrossEncoder

kw_model = KeyBERT(model='all-MiniLM-L6-v2')
cross_model = CrossEncoder('cross-encoder/stsb-roberta-base')

with open("Keyword_models.pkl", "wb") as f:
    pickle.dump({"kw_model": kw_model, "cross_model": cross_model}, f)

print("Models saved as models.pkl")
