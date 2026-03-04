import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

def train_models():
    """Train Logistic Regression and Random Forest on features"""
    df = pd.read_csv("data/processed/features.csv")

    # Target: whether BP>140 or Chol>240 in last 6 months
    df['worsened_next_6_months'] = ((df['bp_mean']>140) | (df['chol_mean']>240)).astype(int)

    X = df.drop(['patient_id','worsened_next_6_months'], axis=1)
    y = df['worsened_next_6_months']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    joblib.dump(lr, "models/logistic_model.pkl")
    print("📊 Logistic Regression trained:")
    print(classification_report(y_test, lr.predict(X_test)))

    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    joblib.dump(rf, "models/random_forest_model.pkl")
    print("📊 Random Forest trained:")
    print(classification_report(y_test, rf.predict(X_test)))

# Optional standalone run
if __name__ == "__main__":
    train_models()