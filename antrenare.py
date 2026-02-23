import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
import joblib
from scipy import stats

# Step 1: Load CSV
df = pd.read_csv("dateAntrenareSTAPGataia.csv", parse_dates=["timestamp"])
df = df.set_index("timestamp")

# Step 2: Data Pre-processing
# Fill missing values (forward fill)
df = df.fillna(method='ffill')

# Remove Outliers
df_no_outliers = df[(np.abs(stats.zscore(df)) < 3).all(axis=1)]

print(df.columns)

# Step 3: Normalize
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(df_no_outliers)

# Save the scaler for later
joblib.dump(scaler, "scaler.save")

# Step 4: Train/test split
X_train, X_val = train_test_split(X_scaled, test_size=0.2, shuffle=False)

# Step 5: Build autoencoder
input_dim = X_train.shape[1]
input_layer = Input(shape=(input_dim,))
encoded = Dense(16, activation='relu')(input_layer)
encoded = Dense(8, activation='relu')(encoded)
decoded = Dense(16, activation='relu')(encoded)
decoded = Dense(input_dim, activation='sigmoid')(decoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')
autoencoder.summary()

# Step 6: Train
history = autoencoder.fit(X_train, X_train,
                          epochs=50,
                          batch_size=32,
                          validation_data=(X_val, X_val),
                          shuffle=False)

# Step 7: Evaluate on validation set
X_val_pred = autoencoder.predict(X_val)
recon_error = np.mean(np.power(X_val - X_val_pred, 2), axis=1)

# Step 8: Save model
autoencoder.save("autoencoder_model.keras")

# Step 9: Determine threshold
percentiles = [95, 97, 99, 99.5, 99.9] # top 5% of validation error, 3%, 1%, ...
for p in percentiles:
    print(f"Anomaly threshold {p}th percentile: {np.percentile(recon_error, p):.6f}") # One of those values must go in THRESHOLD in runtime_realTimeDetection.py (choose arbitrarily)

# Step 10: Flag anomalies
anomaly_flags = recon_error > np.percentile(recon_error, 95)

# Step 11: Plot reconstruction error
plt.figure(figsize=(12, 6))
plt.plot(recon_error, label="Reconstruction Error")
for p in percentiles:
    plt.axhline(np.percentile(recon_error, p), linestyle='--', label=f"{p}th threshold")
plt.title("Autoencoder Validation Reconstruction Error")
plt.xlabel("Validation Sample Index")
plt.ylabel("MSE")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Optional: Save anomalies
val_df = pd.DataFrame(X_val, columns=df.columns)
val_df["recon_error"] = recon_error
val_df["anomaly"] = anomaly_flags
val_df.to_csv("validation_with_anomalies.csv")
