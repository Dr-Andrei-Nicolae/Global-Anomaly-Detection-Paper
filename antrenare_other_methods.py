import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import joblib
from pyod.models.lof import LOF
from scipy import stats
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.utils import resample

# Step 1: Load CSV
df = pd.read_csv("dateAntrenareSTAPGataia.csv", parse_dates=["timestamp"])
df = df.set_index("timestamp")

# Step 2: Data Pre-processing
# Fill missing values (forward fill)
df = df.fillna(method='ffill')

# Remove Outliers
df_no_outliers = df[(np.abs(stats.zscore(df)) < 3).all(axis=1)]

# Step 3: Normalize
myScaler = joblib.load("scaler.save") # same scaler from autoencoder training
X_scaled = myScaler.transform(df_no_outliers) 
    
# Step 4: Training & Saving Other Mehods
# Isolation Forest
iso_forest = IsolationForest(contamination=0.01, random_state=42)
iso_forest.fit(X_scaled)
joblib.dump(iso_forest, "isolation_forest.pkl")

# One-Class SVM
svm_model = OneClassSVM(kernel='linear', nu=0.01)
svm_model.fit(X_scaled)
joblib.dump(svm_model, "svm_model.pkl")

# Local Outlier Factor
lof_model = LOF(n_neighbors=20, contamination=0.01)
lof_model.fit(X_scaled) 
joblib.dump(lof_model, "lof_model.pkl")