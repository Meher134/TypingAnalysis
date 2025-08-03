import pickle
import pandas as pd

with open("Typing_metrics_rf.pkl", "rb") as f:
    bundle = pickle.load(f)

model = bundle["model"]
scaler = bundle["scaler"]
label_encoder = bundle["label_encoder"]
feature_names = bundle["feature_names"]

# Example: Load new data and make predictions
new_data = pd.read_excel("Dataset.xlsx")  # Make sure columns match feature_names
X_new = scaler.transform(new_data[feature_names])
predictions = model.predict(X_new)
predicted_labels = label_encoder.inverse_transform(predictions)

print(predicted_labels)
