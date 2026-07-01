from pathlib import Path

import pandas as pd

from plots import save_plots


DATA_FILE = Path("age_interest_career_dataset.csv")
OUTPUT_DIR = Path("outputs")
CLEAN_FILE = OUTPUT_DIR / "age_interest_career_dataset_cleaned.csv"
ML_FILE = OUTPUT_DIR / "age_interest_career_dataset_ml_ready.csv"

# Always-present numeric inputs used by every student row.
CORE_NUMERIC = [
    "age",
    "attention_span",
    "creativity_score",
    "logical_reasoning",
    "verbal_intelligence",
    "visual_intelligence",
    "social_skills",
    "motor_skills",
]

# Age-group-specific scores are blank when they do not apply to that age group.
GROUP_NUMERIC = [
    "Fairy Tale Interest",
    "Motor Skills (Group Specific)",
    "Color Cards",
    "Reading Books",
    "Science Knowledge",
    "Math Interest",
    "Computer Games",
    "Social Media Usage",
    "Technology Interest",
    "Career Goals",
    "University Choices",
    "Future Planning",
]

# `predicted_job` is categorical too, but later kept as target label.
CATEGORICAL = [
    "gender",
    "age_group",
    "primary_interest",
    "secondary_interest",
    "predicted_job",
]

FEATURE_CATEGORICAL = [
    "gender",
    "age_group",
    "primary_interest",
    "secondary_interest",
]


def load_data(path=DATA_FILE):
    return pd.read_csv(path)


def clean_data(df):
    # Remove repeated records before summaries/training so one student row counts once.
    df = df.drop_duplicates().copy()

    # Force numeric columns to real numbers; invalid values become missing for cleanup.
    for column in CORE_NUMERIC + GROUP_NUMERIC:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Core scores should exist for all rows, so median is safer than dropping rows.
    df[CORE_NUMERIC] = df[CORE_NUMERIC].fillna(df[CORE_NUMERIC].median())
    # Missing group-specific scores mean "not applicable" for that age group.
    df[GROUP_NUMERIC] = df[GROUP_NUMERIC].fillna(0)
    df[CATEGORICAL] = df[CATEGORICAL].fillna("Unknown")

    # Keep values inside documented dataset ranges before model training.
    score_columns = CORE_NUMERIC[1:] + GROUP_NUMERIC
    df["age"] = df["age"].clip(5, 18)
    df[score_columns] = df[score_columns].clip(0, 10)

    return df


def make_ml_ready(clean):
    # Split target first so it is not scaled or one-hot encoded with input features.
    features = clean.drop(columns=["predicted_job"]).copy()
    target = clean["predicted_job"].rename("target_predicted_job")

    # Min-max scaling puts numeric features on same 0-1 range for ML models.
    # ? (value - minimum) / (maximum - minimum)
    numeric = CORE_NUMERIC + GROUP_NUMERIC
    ranges = features[numeric].max() - features[numeric].min()
    features[numeric] = (features[numeric] - features[numeric].min()) / ranges.replace(0, 1)

    # One-hot encoding turns categorical inputs into numeric columns.
    encoded = pd.get_dummies(features, columns=FEATURE_CATEGORICAL, dtype=int)
    return pd.concat([encoded, target], axis=1)


def save_summary(raw, clean, ml_ready):
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Save quick data-quality files for inspection before training.
    summary = pd.DataFrame(
        {
            "raw_missing": raw.isna().sum(),
            "clean_missing": clean.isna().sum(),
            "dtype": clean.dtypes.astype(str),
            "unique_values": clean.nunique(),
        }
    )
    summary.to_csv(OUTPUT_DIR / "data_quality_summary.csv")
    clean[CORE_NUMERIC + GROUP_NUMERIC].describe().round(2).to_csv(
        OUTPUT_DIR / "numeric_summary.csv"
    )
    clean[CATEGORICAL].describe().to_csv(OUTPUT_DIR / "categorical_summary.csv")
    clean[CORE_NUMERIC + GROUP_NUMERIC].corr(numeric_only=True).round(3).to_csv(
        OUTPUT_DIR / "numeric_correlation.csv"
    )
    pd.Series(
        {
            "raw_rows": raw.shape[0],
            "raw_columns": raw.shape[1],
            "clean_rows": clean.shape[0],
            "clean_columns": clean.shape[1],
            "ml_ready_columns": ml_ready.shape[1],
            "duplicates_removed": raw.shape[0] - clean.shape[0],
        }
    ).to_csv(OUTPUT_DIR / "shape_summary.csv")


def main():
    raw = load_data()
    clean = clean_data(raw)
    ml_ready = make_ml_ready(clean)

    OUTPUT_DIR.mkdir(exist_ok=True)
    clean.to_csv(CLEAN_FILE, index=False)
    ml_ready.to_csv(ML_FILE, index=False)
    save_summary(raw, clean, ml_ready)
    save_plots(clean, CORE_NUMERIC, GROUP_NUMERIC, OUTPUT_DIR / "plots")

    print(f"Raw shape: {raw.shape}")
    print(f"Cleaned shape: {clean.shape}")
    print(f"ML-ready shape: {ml_ready.shape}")
    print(f"Cleaned data: {CLEAN_FILE}")
    print(f"ML-ready data: {ML_FILE}")
    print(f"Plots: {OUTPUT_DIR / 'plots'}")


if __name__ == "__main__":
    main()
