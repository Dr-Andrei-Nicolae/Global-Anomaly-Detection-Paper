import pandas as pd
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from scipy.stats import zscore
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor
import joblib
from tensorflow.keras.models import load_model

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

def evaluate_method(name, y_true, y_pred):
    report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
    f1 = report['1.0']['f1-score']
    precision = report['1.0']['precision']
    recall = report['1.0']['recall']
    detected_intervals = count_detected_intervals(get_intervals(y_true), get_intervals(y_pred))
    print(f"\n{name}")
    print(confusion_matrix(y_true, y_pred))
    print(classification_report(y_true, y_pred, target_names=["Normal", "Anomaly"], zero_division=0))
    return {"Method": name, "Precision": precision, "Recall": recall, "F1-score": f1, "Detected Intervals (out of 25)": detected_intervals}

def run_all_anomaly_detectors(file_path):
    df = pd.read_csv(file_path)
    true_labels = df['is_anomaly'].values
    df_inputs = df.drop(columns=['is_anomaly'])

    results = []
    
    myScaler = joblib.load("scaler.save")
    X_scaled = myScaler.transform(df_inputs) # use same scaler from training
    
    # 1. Autoencoder
    model = load_model("autoencoder_model.keras")
    X_pred = model.predict(X_scaled)
    errors = np.mean(np.square(X_scaled - X_pred), axis=1)
    THRESHOLD = 0.044805  # 97th percentile
    pred_labels = (errors >= THRESHOLD).astype(int)
    
    results.append(evaluate_method("Autoencoder", true_labels, pred_labels))
    
    # 2. Isolation Forest -> anomaly detection algorithm, machine learning model (ensemble method based on decision trees), not deep learning
    iso_forest = joblib.load("isolation_forest.pkl")
    iso_preds = iso_forest.predict(X_scaled)
    iso_pred_labels = (iso_preds == -1).astype(int)

    results.append(evaluate_method("Isolation Forest", true_labels, iso_pred_labels))

    # 3. Z-score -> statistical technique for detecting outliers, statistical method, not machine learning
    z_scores = np.abs(zscore(df_inputs))
    z_threshold = 2.5
    z_pred_labels = (z_scores > z_threshold).any(axis=1).astype(int)

    results.append(evaluate_method("Z-Score Thresholding", true_labels, z_pred_labels))
    
    # 4. One-Class SVM ->  anomaly detection technique, machine learning (a form of Support Vector Machine for unsupervised learning), not deep learning
    svm_model = joblib.load("svm_model.pkl")
    svm_preds = svm_model.predict(X_scaled)
    svm_pred_labels = (svm_preds == -1).astype(int)
    
    results.append(evaluate_method("One-Class SVM", true_labels, svm_pred_labels))

    # 5. Local Outlier Factor (LOF) -> density-based anomaly detection algorithm, machine learning / unsupervised learning
    lof_model = joblib.load("lof_model.pkl")
    lof_pred_labels = lof_model.predict(X_scaled)
    
    results.append(evaluate_method("Local Outlier Factor", true_labels, lof_pred_labels))
    
    # 6. IQR Thresholding -> statistical method, not machine learning
    Q1 = df_inputs.quantile(0.25)
    Q3 = df_inputs.quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 2.0 * IQR
    upper_bound = Q3 + 2.0 * IQR
    iqr_mask = ((df_inputs < lower_bound) | (df_inputs > upper_bound)).any(axis=1)
    iqr_pred_labels = iqr_mask.astype(int)

    results.append(evaluate_method("IQR Thresholding", true_labels, iqr_pred_labels))

    # Summary Table Comparison
    print(pd.DataFrame(results).set_index("Method").round(2))

run_all_anomaly_detectors("dateSintetice.csv")