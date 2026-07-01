# Career Dataset Preprocessing

Small pandas project for understanding, cleaning, plotting, and preparing `age_interest_career_dataset.csv` before ML model training.

## First-Time Setup

Use Python 3. Install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing:

```bash
python3 app.py
```

Input: `age_interest_career_dataset.csv`

Outputs:

- `outputs/age_interest_career_dataset_cleaned.csv`
- `outputs/age_interest_career_dataset_ml_ready.csv`
- `outputs/data_quality_summary.csv`
- `outputs/numeric_summary.csv`
- `outputs/categorical_summary.csv`
- `outputs/numeric_correlation.csv`
- `outputs/shape_summary.csv`
- `outputs/plots/*.png`

## Project Structure

- `app.py` - main preprocessing script.
- `plots.py` - matplotlib charts kept separate from cleaning code.
- `age_interest_career_dataset.csv` - source dataset.
- `docs/AboutDataSet.txt` - dataset description.
- `docs/DataCleaning.md` - extra notes, currently empty.
- `requirements.txt` - Python packages.
- `outputs/` - generated cleaned data, ML-ready data, summaries, and plots.
- `Readme.md` - project setup and preprocessing documentation.

## Dataset Understanding

Dataset has 100 instances and 25 features. It is synthetic career-guidance data for students, with demographic columns, cognitive ability scores, age-group-specific interest columns, student interest labels, and `predicted_job` as target.

Feature types:

- Numerical: `age`, cognitive score columns, age-group-specific score columns.
- Categorical: `gender`, `age_group`, `primary_interest`, `secondary_interest`, `predicted_job`.
- Text-like labels: interest and career names are short categorical labels, not free text.

## Data Quality Checks

`app.py` checks:

- Shape before and after cleaning.
- Data types.
- Missing values before and after cleaning.
- Duplicate rows.
- Unique values per feature.
- Numeric summaries.
- Numeric feature correlations.

Current dataset findings:

- Rows: 100.
- Columns: 25.
- Duplicates: 0.
- Missing values appear only in age-group-specific feature columns.
- Scores are in expected range 1-10 where present; missing age-group-specific values become 0 to mean "not applicable".

## Preprocessing Steps

1. Load CSV with pandas.
2. Drop duplicate rows.
3. Convert numeric columns with `pd.to_numeric(..., errors="coerce")`.
4. Fill core numeric missing values with column median.
5. Fill age-group-specific numeric missing values with `0`, because those columns do not apply to every age group.
6. Fill categorical missing values with `Unknown`.
7. Clip `age` to 5-18 and score columns to 0-10.
8. Save cleaned dataset.
9. Scale numeric features with min-max normalization.
10. One-hot encode categorical input features with `pd.get_dummies`.
11. Save ML-ready dataset with `target_predicted_job` left as label target.

## Plotting

Matplotlib code is kept in `plots.py`.

Generated charts:

- Age distribution.
- Age group counts.
- Top predicted careers.
- Cognitive score boxplot.
- Numeric correlation heatmap.
- Top student interests.

These plots give quick understanding before model training: class balance, feature ranges, interest distribution, and correlations.
