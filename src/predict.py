import pandas as pd
import joblib

def predict_risk():
    """Load trained model and features, compute risk scores and levels"""
    df = pd.read_csv("data/processed/features.csv")
    rf = joblib.load("models/random_forest_model.pkl")

    X = df.drop(['patient_id'], axis=1, errors='ignore')
    probs = rf.predict_proba(X)[:,1]
    df['risk_score'] = probs
    df['risk_level'] = pd.cut(probs, bins=[0,0.3,0.6,1], labels=['Low','Medium','High'])

    df.to_csv("data/processed/final_risk_output.csv", index=False)
    print("✅ Risk prediction complete. Sample:")
    print(df[['patient_id','risk_score','risk_level']].head())

# Optional standalone run
if __name__ == "__main__":
    predict_risk()