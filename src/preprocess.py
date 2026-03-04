import pandas as pd

def load_data(path):
    """Load raw CSV"""
    df = pd.read_csv(path, parse_dates=['date'])
    return df

def clean_data(df, output_path=None):
    """Basic cleaning: handle missing values and duplicates and optionally save"""
    df = df.drop_duplicates()

    # Fill missing numerical columns with median
    num_cols = ['systolic_bp','diastolic_bp','cholesterol_total','hdl','ldl','triglycerides','fasting_glucose','heart_rate']
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    # Fill missing categorical columns with mode
    cat_cols = ['gender','smoking_status','diabetes']
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])

    if output_path:
        df.to_csv(output_path, index=False)

    return df

# Optional: allow standalone run
if __name__ == "__main__":
    df = load_data("../data/raw/hypertension_longitudinal_data.csv")
    df = clean_data(df, output_path="../data/processed/cleaned_data.csv")
    print("Preprocessing complete and saved to processed/cleaned_data.csv")