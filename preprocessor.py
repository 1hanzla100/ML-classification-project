import pandas as pd
from sklearn.preprocessing import StandardScaler


# Load all raw CSV files from the raw_data directory.
files = ["raw_data/datatraining.csv", "raw_data/datatest.csv", "raw_data/datatest2.csv"]
dataframes = [pd.read_csv(file) for file in files]

# Combine the three datasets into one dataframe.
df = pd.concat(dataframes, ignore_index=True)

# Show basic dataset size information.
print(f"Instances: {df.shape[0]}")
print(f"Features before preprocessing: {df.shape[1] - 1}")

# Show data types for each column.
print("\nData types:")
print(df.dtypes)

# Show missing values before cleaning.
print("\nMissing values before cleaning:")
print(df.isna().sum())

# Convert date strings to datetime so invalid timestamps become visible.
df["date"] = pd.to_datetime(df["date"], errors="coerce")

# Show invalid timestamp count as anomaly check.
print(f"\nInvalid dates: {df['date'].isna().sum()}")

# Keep only real sensor features and target because date is not a direct sensor measurement.
feature_columns = ["Temperature", "Humidity", "Light", "CO2", "HumidityRatio"]
target_column = "Occupancy"
df = df[feature_columns + [target_column]]

# Convert feature columns to numeric values in case any CSV value was read as text.
df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors="coerce")

# Fill missing numeric feature values with medians.
df[feature_columns] = df[feature_columns].fillna(df[feature_columns].median())

# Fill missing target values with the mode if any exist.
if df[target_column].isna().sum() > 0:
    df[target_column] = df[target_column].fillna(df[target_column].mode()[0])

# Convert target to integer class labels.
df[target_column] = df[target_column].astype(int)

# Show target balance after cleaning.
print("\nTarget class counts:")
print(df[target_column].value_counts().sort_index())

# Show feature relevance through correlation with the target.
print("\nCorrelation with target:")
print(df.corr()[target_column].sort_values(ascending=False))

# Show possible outliers using the IQR rule without removing valid sensor readings.
print("\nIQR outlier counts:")
for column in feature_columns:
    q1 = df[column].quantile(0.25)
    q3 = df[column].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    count = ((df[column] < lower) | (df[column] > upper)).sum()
    print(f"{column}: {count}")

# Scale numeric sensor features with z-score standardization.
scaler = StandardScaler()
df[feature_columns] = scaler.fit_transform(df[feature_columns])

# Show missing values after cleaning.
print("\nMissing values after cleaning:")
print(df.isna().sum())

# Save the preprocessed dataframe for model training.
df.to_csv("processed_data.csv", index=False)
print("\nSaved processed_data.csv")
