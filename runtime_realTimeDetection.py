import pandas as pd
import numpy as np
import tensorflow as tf
import joblib

# === Load trained model and scaler ===
autoencoder = tf.keras.models.load_model("autoencoder_model.keras")
scaler = joblib.load("scaler.save")

# === Configuration ===
THRESHOLD = 0.044805  # Set based on your training reconstruction error, see step 9 in antrenare.py
TOP_K_FEATURES = 3  # How many top contributors to show

# === Load new data to analyze ===
new_data = pd.read_csv("dateSinteticeFaraAnomalii_97.csv")

# Optional: Preprocess if needed
new_data = new_data.fillna(method='ffill')

# === Normalize ===
X_scaled = scaler.transform(new_data)

# === Predict and compute reconstruction errors ===
X_pred = autoencoder.predict(X_scaled)
recon_error_total = np.mean(np.square(X_scaled - X_pred), axis=1)
recon_error_per_feature = np.square(X_scaled - X_pred)

# === Flag anomalies ===
anomalies = recon_error_total > THRESHOLD
feature_names = new_data.columns

# === Build result DataFrame ===
result_df = new_data.copy()
result_df["reconstruction_error"] = recon_error_total
result_df["anomaly"] = anomalies

# === Root-cause analysis: Top features per sample ===
top_features_col = []
for i in range(len(recon_error_per_feature)):
    feature_errors = recon_error_per_feature[i]
    top_idxs = np.argsort(feature_errors)[::-1][:TOP_K_FEATURES]
    top_features = [f"{feature_names[idx]} (err={feature_errors[idx]:.4f})" for idx in top_idxs]
    top_features_col.append(", ".join(top_features))

result_df["top_contributing_features"] = top_features_col

# === Output ===
print(result_df[["reconstruction_error", "anomaly", "top_contributing_features"]])

# === Save to file (optional) ===
result_df.to_csv("anomaly_detection_report2.csv", index=False)

