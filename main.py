import os

# Create folders
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Step 1: Preprocess
from src.preprocess import load_data, clean_data
raw_path = "data/raw/hypertension_longitudinal_data.csv"
df = load_data(raw_path)
df = clean_data(df, output_path="data/processed/cleaned_data.csv")
print("✅ Preprocessing complete.")

# Step 2: Feature Engineering
from src.features import create_features
features_df = create_features(df)
features_df.to_csv("data/processed/features.csv", index=False)
print("✅ Feature engineering complete.")

# Step 3: Train
from src.train import train_models
train_models()
print("✅ Training complete.")

# Step 4: Predict
from src.predict import predict_risk
predict_risk()
print("✅ Prediction complete.")