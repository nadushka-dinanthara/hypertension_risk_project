import pandas as pd

def create_features(df):
    """Create trend and statistical features over past 6 months per patient"""
    df = df.sort_values(['patient_id', 'date'])
    feature_list = []

    for pid, group in df.groupby('patient_id'):
        if len(group) < 6:
            continue  # skip patients with less than 6 months

        last_6 = group.tail(6)
        features = {
            'patient_id': pid,
            'age': last_6['age'].iloc[-1],
            'bmi': last_6['bmi'].iloc[-1],
            'gender': 1 if last_6['gender'].iloc[-1]=='Male' else 0,
            'smoking_status': 1 if last_6['smoking_status'].iloc[-1]=='Yes' else 0,
            'diabetes': 1 if last_6['diabetes'].iloc[-1]=='Yes' else 0,
            'bp_slope': (last_6['systolic_bp'].iloc[-1] - last_6['systolic_bp'].iloc[0])/6,
            'chol_slope': (last_6['cholesterol_total'].iloc[-1] - last_6['cholesterol_total'].iloc[0])/6,
            'bp_std': last_6['systolic_bp'].std(),
            'chol_std': last_6['cholesterol_total'].std(),
            'bp_mean': last_6['systolic_bp'].mean(),
            'chol_mean': last_6['cholesterol_total'].mean(),
        }
        feature_list.append(features)

    features_df = pd.DataFrame(feature_list)
    return features_df

# Optional: allow standalone run
if __name__ == "__main__":
    df = pd.read_csv("../data/processed/cleaned_data.csv", parse_dates=['date'])
    features_df = create_features(df)
    features_df.to_csv("../data/processed/features.csv", index=False)
    print("Features created and saved to processed/features.csv")