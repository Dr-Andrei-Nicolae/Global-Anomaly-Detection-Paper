from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
import joblib
import matplotlib.pyplot as plt
from itertools import groupby

# === Load and prepare data ===
df = pd.read_csv("dateSintetice.csv")
true_labels = df['is_anomaly'].values
df = df.drop(columns=['is_anomaly'])

# Scale
scaler = joblib.load("scaler.save")
X_scaled = scaler.transform(df)  # In practice, use the same scaler from training!

# === Load trained model ===
model = load_model("autoencoder_model.keras")

# === Run inference ===
X_pred = model.predict(X_scaled)
errors = np.mean(np.square(X_scaled - X_pred), axis=1)

# === Classify using threshold ===
THRESHOLD = 0.044805  # Replace with your real value
pred_labels = (errors >= THRESHOLD).astype(int)

# === Evaluate ===
print(confusion_matrix(true_labels, pred_labels))
print(classification_report(true_labels, pred_labels, target_names=['Normal', 'Anomaly']))

################################################# Graphic representation #################################################
def get_intervals(array):
    intervals = []
    in_interval = False
    start = 0
    for i, val in enumerate(array):
        if val == 1 and not in_interval:
            start = i
            in_interval = True
        elif val == 0 and in_interval:
            intervals.append((start, i - 1))
            in_interval = False
    if in_interval:
        intervals.append((start, len(array) - 1))
    return intervals

def count_detected_intervals(true_intervals, pred_intervals):
    detected = 0
    for t_start, t_end in true_intervals:
        for p_start, p_end in pred_intervals:
            if not (p_end < t_start or p_start > t_end):  # Check for overlap
                detected += 1
                break
    return detected

def get_missed_intervals(true_intervals, pred_intervals):
    missed = []
    for t_start, t_end in true_intervals:
        overlap_found = False
        for p_start, p_end in pred_intervals:
            if not (p_end < t_start or p_start > t_end):  # Overlap exists
                overlap_found = True
                break
        if not overlap_found:
            missed.append((t_start, t_end))
    return missed

""" 
def get_intervals(array):
    intervals = []
    in_interval = False
    start = 0
    for i, val in enumerate(array):
        if val == 1 and not in_interval:
            start = i
            in_interval = True
        elif val == 0 and in_interval:
            intervals.append((start, i - 1))
            in_interval = False
    if in_interval:
        intervals.append((start, len(array) - 1))
    return intervals

true_intervals_list = get_intervals(true_labels)
"""
# === Count continuous anomaly intervals ===
true_intervals_list = get_intervals(true_labels)
pred_intervals_list = get_intervals(pred_labels)

detected_intervals = count_detected_intervals(true_intervals_list, pred_intervals_list)
missed_intervals = get_missed_intervals(true_intervals_list, pred_intervals_list)

print(f"Missed intervals ({len(missed_intervals)}):")
for start, end in missed_intervals:
    print(f"Missed interval from {start} to {end}")

# === Plotting ===
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 6), sharex=True)

# Plot actual anomalies
ax1.plot(true_labels, color='blue', label='Actual')
"""
# Highlight intervals and show starting index
for start, end in true_intervals_list:
    ax1.axvspan(start, end, color='blue', alpha=0.3)
    ax1.text(start, 1.05, str(start), rotation=90, color='blue', fontsize=8, ha='center', va='bottom')
"""
ax1.set_title(f"Actual Anomalies ({len(true_intervals_list)})")
ax1.set_ylabel("is_anomaly")
ax1.legend(loc="upper right")

# Plot identified anomalies
ax2.plot(pred_labels, color='red', label='Identified')
ax2.set_title(f"Autoencoder Identified Anomalies ({detected_intervals})")
ax2.set_ylabel("Autoencoder Output")
ax2.set_xlabel("Time Step / Index")
ax2.legend(loc="upper right")

plt.tight_layout()
plt.show()
