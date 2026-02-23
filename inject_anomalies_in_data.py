import pandas as pd
import numpy as np

def inject_anomalies(df, anomalies_config):
    df_anom = df.copy(deep=True)
    anomaly_labels = np.zeros(len(df))

    for config in anomalies_config:
        var = config['variable']
        idx = config['start_index']
        length = config['length']
        kind = config['type']
        severity = config.get('severity', 1.0)

        if var not in df.columns and kind != 'feature_interaction':
            continue

        if kind != 'feature_interaction':
            df_anom[var] = df_anom[var].astype(float)
        
        if kind == 'spike':
            df_anom.loc[idx:idx+length-1, var] *= (1 + severity)
        elif kind == 'drop':
            df_anom.loc[idx:idx+length-1, var] *= (1 - severity)
        elif kind == 'driftUp':
            drift = np.linspace(0, severity, length)
            df_anom.loc[idx:idx+length-1, var] += drift
        elif kind == 'driftDown':
            drift = np.linspace(0, severity, length)
            df_anom.loc[idx:idx+length-1, var] -= drift
        elif kind == 'feature_interaction': # simulate a logical inconsistency between two or more features (e.g., Feature A increases while Feature B decreases, which shouldn’t normally happen).
            vars = config['variables']  # List of involved variables
            if len(vars) < 2 or not all(v in df.columns for v in vars):
                continue
            # Introduce contradictory behavior: e.g., one up, others down
            for i, var in enumerate(vars):
                df_anom[var] = df_anom[var].astype(float)
                if i % 2 == 0:
                    df_anom.loc[idx:idx+length-1, var] += severity
                else:
                    df_anom.loc[idx:idx+length-1, var] -= severity
        elif kind == 'pattern_replacement': # replace a segment of the time series with a previously seen (but different context) pattern.
            pattern_start = config['pattern_start_index']
            if var not in df.columns:
                continue
            # Replace the anomaly segment with a copied pattern from elsewhere
            pattern = df[var].iloc[pattern_start:pattern_start+length].values
            if len(pattern) == length:
                df_anom.loc[idx:idx+length-1, var] = pattern

        anomaly_labels[idx:idx+length-1] = 1
        
    df_anom['is_anomaly'] = anomaly_labels
    return df_anom

# Usage
df = pd.read_csv("dateSinteticeFaraAnomalii_97.csv")

# Define synthetic anomalies
anomalies = [
    # 1
    {'variable': 'ns=1;s=t|F1_Debit', 'start_index': 176000, 'length': 10, 'type': 'spike', 'severity': 0.25},
    
    # 2
    {'variable': 'ns=1;s=t|F3_Debit', 'start_index': 1350, 'length': 15, 'type': 'drop', 'severity': 1},
    
    # 3
    {'variable': 'ns=1;s=t|F3_Presiune', 'start_index': 200, 'length': 5, 'type': 'spike', 'severity': 1.2},
    {'variable': 'ns=1;s=t|F3_Debit', 'start_index': 200, 'length': 5, 'type': 'drop', 'severity': 0.35},
    {'variable': 'ns=1;s=t|F3_Turatia_Pompa', 'start_index': 200, 'length': 5, 'type': 'spike', 'severity': 0.45},
    
    # 4
    {'variable': 'ns=1;s=t|F7_Presiune', 'start_index': 250, 'length': 40, 'type': 'spike', 'severity': 2.5},
    
    # 5
    {'type': 'pattern_replacement', 'variable': 'ns=1;s=t|suma_deb_foraje', 'start_index': 350, 'length': 40, 'pattern_start_index': 165000},
    
    # 6
    {'variable': 'ns=1;s=t|F1_Debit', 'start_index': 500, 'length': 500, 'type': 'driftUp', 'severity': 6.5},
    {'variable': 'ns=1;s=t|F2_Debit', 'start_index': 500, 'length': 500, 'type': 'driftUp', 'severity': 6.5},
    {'variable': 'ns=1;s=t|F3_Debit', 'start_index': 500, 'length': 500, 'type': 'driftUp', 'severity': 3.5},
    {'variable': 'ns=1;s=t|F4_Debit', 'start_index': 500, 'length': 500, 'type': 'driftUp', 'severity': 3.5},
    {'variable': 'ns=1;s=t|F7_Debit', 'start_index': 500, 'length': 500, 'type': 'driftUp', 'severity': 3.5},
    {'variable': 'ns=1;s=t|suma_deb_foraje', 'start_index': 500, 'length': 500, 'type': 'driftDown', 'severity': 8},
    
    # 7
    {'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 1500, 'length': 100, 'type': 'driftUp', 'severity': 2},
    
    # 8
    {'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 1700, 'length': 5, 'type': 'drop', 'severity': 0.3},
    
    # 9
    {'variable': 'ns=1;s=t|OPCTC1UA', 'start_index': 105000, 'length': 100, 'type': 'spike', 'severity': 0.2},
    
    # 10
    {'variable': 'ns=1;s=t|OPCTC1UA', 'start_index': 2200, 'length': 50, 'type': 'drop', 'severity': 0.25},
    
    # 11
    {'variable': 'ns=1;s=t|OPCTOUA', 'start_index': 7000, 'length': 75, 'type': 'spike', 'severity': 0.15},
    
    # 12
    #{'variable': 'ns=1;s=t|OPCTOUA', 'start_index': 7500, 'length': 50, 'type': 'drop', 'severity': 0.33},
    
    #13
    {'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 8000, 'length': 200, 'type': 'driftDown', 'severity': 2},
    {'variable': 'ns=1;s=t|OPCTC1UA', 'start_index': 8000, 'length': 200, 'type': 'driftDown', 'severity': 200},
    {'variable': 'ns=1;s=t|OPCTOUA', 'start_index': 8000, 'length': 200, 'type': 'driftUp', 'severity': 1},
    {'variable': 'ns=1;s=t|suma_deb_foraje', 'start_index': 8000, 'length': 200, 'type': 'spike', 'severity': 0.18},
    
    #14
    {'variable': 'ns=1;s=t|TT1', 'start_index': 10000, 'length': 10, 'type': 'spike', 'severity': 0.05},
    
    #15
    #{'variable': 'ns=1;s=t|TT1', 'start_index': 10500, 'length': 10, 'type': 'drop', 'severity': 0.45},
    
    #16
    {'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 11000, 'length': 50, 'type': 'driftDown', 'severity': 0.45},
    {'variable': 'ns=1;s=t|TT1', 'start_index': 11000, 'length': 50, 'type': 'spike', 'severity': 0.3},
    
    #17
    {'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 100000, 'length': 30, 'type': 'driftDown', 'severity': 0.3},
    {'type': 'feature_interaction', 'variables': ['ns=1;s=t|TT1', 'ns=1;s=t|ACL1_CL'], 'start_index': 100000, 'length': 30, 'severity': 1, 'variable': ''},
    
    #18
    #{'variable': 'ns=1;s=t|SPD_Debit', 'start_index': 85000, 'length': 75, 'type': 'driftDown', 'severity': 1.75},
    
    #19
    {'variable': 'ns=1;s=t|SPD_Debit', 'start_index': 70000, 'length': 10, 'type': 'driftUp', 'severity': 9},
    
    #20
    #{'variable': 'ns=1;s=t|SPD_Debit', 'start_index': 120000, 'length': 5, 'type': 'spike', 'severity': 0.25},
    
    #21
    {'variable': 'ns=1;s=t|SPD_Debit', 'start_index': 22000, 'length': 5, 'type': 'drop', 'severity': 0.35},
    {'variable': 'ns=1;s=t|suma_deb_foraje', 'start_index': 22000, 'length': 5, 'type': 'spike', 'severity': 0.35},
    {'variable': 'ns=1;s=t|OPCTC1UA', 'start_index': 22000, 'length': 5, 'type': 'drop', 'severity': 0.25},
    
    #22
    {'variable': 'ns=1;s=t|SPD_Debit', 'start_index': 25000, 'length': 60, 'type': 'drop', 'severity': 0.35},
    {'variable': 'ns=1;s=t|SPD_Presiune1', 'start_index': 25000, 'length': 60, 'type': 'spike', 'severity': 0.35},
    {'variable': 'ns=1;s=t|SPD_Presiune2', 'start_index': 25000, 'length': 60, 'type': 'spike', 'severity': 0.45},
    
    #23
    {'variable': 'ns=1;s=t|SPD_Presiune1', 'start_index': 27000, 'length': 100, 'type': 'spike', 'severity': 0.75},
    
    #24
    {'variable': 'ns=1;s=t|TpH3', 'start_index': 50000, 'length': 100, 'type': 'drop', 'severity': 0.5},
    {'variable': 'ns=1;s=t|TC2', 'start_index': 50000, 'length': 100, 'type': 'spike', 'severity': 0.5},
    {'variable': 'ns=1;s=t|TT2', 'start_index': 50000, 'length': 100, 'type': 'spike', 'severity': 0.5},
    
    #25
    {'variable': 'ns=1;s=t|TpH3', 'start_index': 55000, 'length': 200, 'type': 'driftUp', 'severity': 5},
    {'variable': 'ns=1;s=t|TC2', 'start_index': 55000, 'length': 200, 'type': 'driftDown', 'severity': 200},
    {'variable': 'ns=1;s=t|TT2', 'start_index': 55000, 'length': 200, 'type': 'driftUp', 'severity': 0.2},
    
    #26
    {'type': 'feature_interaction', 'variables': ['ns=1;s=t|F3_Presiune', 'ns=1;s=t|F3_Debit'], 'start_index': 128000, 'length': 5, 'severity': 2.0, 'variable': ''},
    
    #27
    #{'type': 'pattern_replacement', 'variable': 'ns=1;s=t|TpH3', 'start_index': 93000, 'length': 100, 'pattern_start_index': 50},
    
    #28
    {'type': 'pattern_replacement', 'variable': 'ns=1;s=t|OPCTpH1UA', 'start_index': 140000, 'length': 100, 'pattern_start_index': 0},
    
    #29
    {'type': 'feature_interaction', 'variables': ['ns=1;s=t|F1_Presiune', 'ns=1;s=t|F1_Debit'], 'start_index': 155000, 'length': 100, 'severity': 5.0, 'variable': ''},
    {'type': 'pattern_replacement', 'variable': 'ns=1;s=t|ACL1_CL', 'start_index': 155000, 'length': 100, 'pattern_start_index': 170000},
    
    #30
    {'type': 'feature_interaction', 'variables': ['ns=1;s=t|TT2', 'ns=1;s=t|TC2'], 'start_index': 168000, 'length': 50, 'severity': 7.0, 'variable': ''},
    {'type': 'feature_interaction', 'variables': ['ns=1;s=t|F7_Presiune', 'ns=1;s=t|F7_Turatia_Pompa'], 'start_index': 168000, 'length': 50, 'severity': 2.5, 'variable': ''},
    {'type': 'pattern_replacement', 'variable': 'ns=1;s=t|OPCACL2_CLUA', 'start_index': 140000, 'length': 100, 'pattern_start_index': 0},
    {'type': 'pattern_replacement', 'variable': 'ns=1;s=t|OPCTC1UA', 'start_index': 140000, 'length': 100, 'pattern_start_index': 0},
]

df_anom = inject_anomalies(df, anomalies)
df_anom.to_csv("dateSintetice.csv", index=False)
