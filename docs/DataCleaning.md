# Machine Learning — Consolidated Study Notes
### Lectures 7, 8 & 9 | Dr. Husnain Ashfaq

---

## 📘 LECTURE 7 — Bias, Variance & Regularization

### 1. What is Bias?
- Bias = difference between the model's **average prediction** and the **true value**.
- **High bias** → model is too simple, ignores patterns in data, has high error on *both* training and test data.
- High bias = **Underfitting**.

### 2. What is Variance?
- Variance = how much predictions **change/scatter** for different training data.
- **High variance** → model is too complex, fits noise, does great on training data but poorly on test data.
- High variance = **Overfitting**.

### 3. Archery Analogy (memorize this!)
| Bias | Variance | Result |
|---|---|---|
| Low | Low | 🎯 Ideal model |
| High | Low | Clustered but off-target → Underfitting |
| Low | High | Scattered around center → Overfitting |
| High | High | Scattered and off-target → Worst case |

- **Bias** = accuracy (how far off on average)
- **Variance** = consistency (how spread out predictions are)

### 4. Underfitting vs Best Fit vs Overfitting
- **Underfitting**: high bias → high error on train AND test.
- **Best Fit**: low bias, low variance → low error on both.
- **Overfitting**: high variance → very low train error, high test error.

### 5. Bias-Variance Tradeoff Formula
**Total Error = Bias² + Variance + Irreducible Noise**
- Bias² → model too simple, misses real patterns.
- Variance → model too complex, chases noise.
- Noise → random error that can never be removed.

### 6. Fixing High Bias (Underfitting)
1. Add more input features.
2. Add polynomial features (x², x³, x·y) for non-linearity.
3. Increase model complexity (deeper model).

### 7. Fixing High Variance (Overfitting)
1. Get more training data.
2. Reduce number of features (remove irrelevant ones).
3. Use regularization or a simpler model.

### 8. Regularization — Core Idea
Adds a **penalty** to the cost function to stop coefficients (θ) from growing too large → keeps the model simpler → generalizes better.

### 9. L2 Regularization (Ridge Regression)
- Formula: `J(θ) = MSE + (λ/2)·Σθⱼ²`
- Penalizes **squared** coefficients.
- Shrinks coefficients toward zero but **never exactly zero**.
- Good for **multicollinearity** (many correlated features).
- Good default choice for regression problems.

### 10. L1 Regularization (Lasso Regression)
- Formula: `J(θ) = MSE + λ·Σ|θⱼ|`
- Penalizes **absolute value** of coefficients.
- **Can force coefficients to exactly zero** → automatic feature selection.
- Best when you believe only some features actually matter.

### 11. Ridge vs Lasso — Quick Comparison
| Method | Bias | Variance | Feature Selection |
|---|---|---|---|
| Ridge (L2) | Slight ↑ | ↓ | ❌ No |
| Lasso (L1) | Slight ↑ | ↓↓ | ✅ Yes |

### 12. Effect of λ (Lambda) — the regularization strength
- **High λ** → strong shrinkage → **Underfitting** (high bias, low variance)
- **Low λ** → weak shrinkage → **Overfitting** (low bias, high variance)
- **λ = 0** → no regularization at all (plain regression)
- λ must always be ≥ 0.
- Search λ on a **log scale**: 0.001, 0.01, 0.1, 1, 10, 100
- Use `RidgeCV` / `LassoCV` in sklearn to auto-select λ via cross-validation.

### 13. Elastic Net
- Formula: `J(θ) = MSE + λ₁·Σ|θⱼ| + λ₂·Σθⱼ²` (L1 + L2 combined)
- Shrinks coefficients AND can select features.
- Best when features are **correlated** and only some are relevant.

### 14. Why Cross-Validation (CV)?
- Needed to choose the best λ **without** touching the test set.
- **K-Fold CV**: split training data into K folds → train on K−1, validate on 1 → rotate K times.
- Common choice: K = 5 or K = 10.
- Pick the λ with the **lowest average validation error**.
- **LOOCV** = Leave-One-Out CV (K = n); very accurate but expensive.

### 15. Why CV Works (key insight)
- In each fold rotation, the held-out fold was **never seen** during that round's training → it acts like genuine unseen data.
- Rotating through all folds means every sample is validated exactly once.
- Averaging 5 (or K) independent error scores gives a more **stable, reliable** estimate than one single train/test split.

### 16. Train / Validation / Test — Three Roles
| Set | Purpose |
|---|---|
| **Training Set** | Model learns parameters (θ) here |
| **Validation Set (CV)** | Used to tune hyperparameters like λ |
| **Test Set** | Used **once only**, at the very end, to report final performance |

- Example split: 1000 samples → 800 train / 200 test.
- **Golden Rule: Test set must NEVER be touched during training or CV** — treat it as "future" unseen data.

### 17. Correct Workflow (memorize the order!)
1. Split data → Training (80%) + Test (20%)
2. Run K-fold CV **on training data only** → pick best λ
3. Train final model on **all** training data using best λ
4. Evaluate **once** on test set → report as final accuracy

### 18. Data Leakage
- Happens when test data info leaks into training/validation.
- Leads to **overly optimistic**, misleading performance results.
- Avoid by always keeping the test set fully isolated until final evaluation.

### 19. Numerical Example Takeaways (Ridge vs Lasso gradient descent)
- Ridge gradient term: `λ·θ` → shrinkage proportional to weight size (smooth, gradual shrink).
- Lasso gradient term: `λ·sign(θ)` → shrinkage is a **constant** amount regardless of weight size → can push small weights all the way to zero over iterations.

### 🔑 Lecture 7 Summary Table
| Concept | Key Point | Fix / Use When |
|---|---|---|
| High Bias | Underfitting — model too simple | More features / complexity |
| High Variance | Overfitting — model too complex | More data / regularization |
| Ridge (L2) | Shrinks coefficients, never zero | Multicollinearity |
| Lasso (L1) | Zeroes out weak features | Feature selection needed |
| Elastic Net | L1 + L2 combined | Many correlated features |
| λ Tuning | High λ = underfit; Low λ = overfit | Cross-validate on log scale |

---

## 📗 LECTURE 8 — Data Preprocessing & Cleaning (EDA Foundations)

### 1. Why Preprocessing Matters
- Models can't tell if data is clean or meaningful — they just find patterns in whatever they're given.
- Preprocessing is arguably the **most important step** in ML — improves accuracy, reduces training time, and makes results more interpretable.

### 2. Main Preprocessing Activities
- Handling missing values
- Removing outliers
- Scaling features
- Transforming categorical variables
- Correcting skewed distributions
- Preparing text/image data

### 3. Types of Data
**Numerical**
- *Continuous*: any value in a range (temperature, price) — sensitive to scaling/outliers.
- *Discrete*: specific values only (number of children) — usually integers.

**Categorical**
- *Nominal*: no order (gender, city, color) → use one-hot or label encoding.
- *Ordinal*: has order (education level) → map to integers respecting order.

**Text Data**
- Needs conversion to numbers via Bag of Words, TF-IDF, or word embeddings.

**Image Data**
- Pixel matrices (grayscale 0–255, RGB has 3 channels). For regression, extract features like brightness, color histograms, edges.

**Time Series Data**
- Ordered sequences (stock prices). Needs special handling: missing time points, scaling, trend/seasonality removal.

### 4. Exploratory Data Analysis (EDA)
- Process of examining data (statistically + visually) to understand its main characteristics **before** modeling.
- Goal: understand "what the data says," not what we assume.
- EDA comes **before** feature engineering, preprocessing, and model training.

### 5. Measures of Central Tendency
**Mean (μ)** — the average.
- Very sensitive to outliers.
- Example: [60,70,80,90,100] → mean = 80. Replace 100 with 500 → mean jumps to 160!

**Median** — the middle value when sorted.
- Odd N → middle value. Even N → average of two middle values.
- **Robust to outliers** — doesn't change much even with an extreme value.

**Mode** — most frequently occurring value.
- Best for categorical data.
- Example: [A,A,B,C,C,C,D] → Mode = C.

### 6. Measures of Dispersion (Spread)
- Two datasets can have the same mean but very different spread — central tendency alone isn't enough.

**Variance (σ²)**
- Average of squared deviations from the mean.
- Low variance = values close to mean; high variance = values far/spread out.

**Standard Deviation (σ)**
- Square root of variance.
- Same units as the original data (easier to interpret than variance).

### 7. Skewness & Kurtosis
| Skew Type | Shape | Relationship |
|---|---|---|
| Right (Positive) | Tail extends right | Mean > Median |
| Left (Negative) | Tail extends left | Mean < Median |
| Zero Skew | Symmetric | Mean = Median |

**Kurtosis** — measures frequency of extreme values.
- High kurtosis → more outliers, sharper peak, heavier tails.
- Low kurtosis → fewer outliers, flatter peak.

### 8. Covariance
- Shows how two variables move **together**.
| Cov(X,Y) | Meaning |
|---|---|
| > 0 | X and Y increase together |
| < 0 | X increases → Y decreases |
| = 0 | No linear relationship |
- Limitation: depends on units of measurement → can't compare across datasets.

### 9. Correlation (r) — Standardized Covariance
| r | Meaning |
|---|---|
| +1 | Perfect positive relationship |
| 0 | No relationship |
| −1 | Perfect negative relationship |
- Unlike covariance, correlation tells you **strength** of the relationship (not just direction) and is unit-independent.

---

## 📙 LECTURE 9 — Missing Data, Encoding, Scaling, Outliers & Skewness

### 1. Why Missing Data is Dangerous
- Models don't understand "missing" — they may treat it as 0 or crash entirely (NaN errors).
- Example: Bank dataset with missing "Income" — if treated as 0, wrongly flags high-value clients as high-risk.
- Consequences: wrong predictions, biased training, model crashes.

### 2. Types of Missing Data
| Type | Meaning | Example | Handling |
|---|---|---|---|
| **MCAR** (Completely at Random) | Missingness unrelated to any data | Sensor randomly failed | Simple deletion OK |
| **MAR** (at Random) | Depends on *other observed* variables | High earners skip income field | Impute using correlated features |
| **MNAR** (Not at Random) | Depends on the missing value itself | High-debt people hide debt | Hardest — needs advanced modeling |

### 3. Deletion Methods
- **Listwise Deletion**: remove rows with any missing value. Simple, but shrinks dataset and can bias results if not MCAR.
- **Column Removal**: drop a feature if too much (e.g., >50%) is missing.

### 4. Imputation Methods
| Method | Used For | Notes |
|---|---|---|
| **Mean Imputation** | Numerical | Simple; reduces variance, can bias correlations |
| **Median Imputation** | Numerical | More robust to outliers than mean |
| **Mode Imputation** | Categorical | Fill with most frequent category |
| **Forward/Backward Fill** | Time Series | Fill with previous or next valid value |

Example (Mean): [20, NaN, 25, 27] → mean of (20,25,27)=24 → NaN becomes 24.

### 5. Why Categorical Data Needs Encoding
- ML algorithms need **numbers** (for distance, gradients, dot products).
- Categorical labels have no inherent numeric meaning.
- Algorithms needing encoded input: Linear/Logistic Regression, KNN, SVM, Neural Networks.

### 6. Two Main Encoding Methods
**Label Encoding**
- Assigns an integer to each category (0,1,2...).
- ✅ Use only for **ordinal** data (Small<Medium<Large, Matric<Bachelor<PhD).
- ❌ Don't use for nominal data (Color, City) — creates false ordering (e.g., Green > Blue > Red is meaningless).

**One-Hot Encoding**
- Creates a separate binary (0/1) column for each category.
- ✅ Use for **nominal** (unordered) data (City, Color, Country).
- No false order introduced; all categories treated equally.
- Downside: creates many columns if there are many categories.

### 7. Feature Scaling — Why It Matters
- Features on very different scales bias models that use **distance** or **gradients**.
- Affects: Linear/Logistic Regression, Neural Networks (gradient-based); KNN, K-Means, SVM (distance-based).
- Example: Area (1000–2000) vs Age (5–20) → Area dominates unless scaled.

### 8. Min-Max Normalization
- Formula: `X_norm = (X − X_min) / (X_max − X_min)` → scales to [0,1]
- Use for: Neural Networks (sigmoid/tanh), KNN, K-Means, when no extreme outliers.
- Sensitive to outliers.

### 9. Z-Score Standardization
- Formula: `Z = (X − μ) / σ` → mean = 0, std = 1
- Use for: data with outliers, PCA, K-Means, Logistic Regression, when features have different units.
- More robust to outliers than Min-Max.

### 10. Outlier Detection via Z-Score
| Z-Score | Meaning |
|---|---|
| Z = 0 | Exactly at mean |
| \|Z\| > 2 | Possible outlier — review |
| \|Z\| > 3 | Definite outlier — flag/remove |

**Rule of thumb:** Keep |Z|≤3, Review |Z|>2, Remove |Z|>3.

### 11. Outlier Detection via IQR (Interquartile Range)
- More robust than Z-score for **skewed** distributions.
- `IQR = Q3 − Q1`
- Lower bound = `Q1 − 1.5×IQR`; Upper bound = `Q3 + 1.5×IQR`
- Any value outside these bounds = outlier.

### 12. Handling Outliers — 3 Techniques
| Technique | How | Pros / Cons |
|---|---|---|
| **Removal** | Delete outlier rows | Simple, but loses data — only for genuine errors |
| **Transformation** | Log/sqrt/cube-root to compress range | Keeps all data, but changes value interpretation |
| **Model-Based** | Use robust models (Random Forest, XGBoost) | No data loss, but must pick right model |

**Rule of thumb:** Remove if data-entry error → Transform if genuine extreme value → Use robust models if removal isn't possible.

### 13. Skewness & Transformations
- **Positive (Right) Skew**: Mean > Median, long right tail. E.g., income, house prices.
- **Negative (Left) Skew**: Mean < Median, long left tail. E.g., age at retirement.

| Transformation | Formula | Effect |
|---|---|---|
| **Log** | X' = log(X+1) | Strongly compresses large values; tames positive skew |
| **Square Root** | X' = √X | Milder compression than log |
| **Cube Root** | X' = ∛X | Handles both positive AND negative skew |

### 🔑 Lecture 9 Full Preprocessing Pipeline (memorize this order!)
1. **Handle Missing Data** → Identify MCAR/MAR/MNAR → Delete or Impute
2. **Encode Categorical Features** → Ordinal→Label Encoding, Nominal→One-Hot
3. **Scale/Normalize Features** → Min-Max for NN/KNN, Z-score for PCA/clustering/regression
4. **Detect & Handle Outliers** → Z-score or IQR → Remove/Transform/Robust models
5. **Correct Skewness** → Log/sqrt/cube-root for skewed features
6. **Ready for Modeling** → Clean, encoded, scaled, outlier-free data

---

## 🧠 Quick Cross-Lecture Connections
- Lecture 8's **EDA** (mean, median, skewness, correlation) sets up **why** Lecture 9's preprocessing steps (imputation, scaling, outlier handling) are needed.
- Lecture 9's **outlier/scaling** work directly affects Lecture 7's **bias-variance** behavior — e.g., unscaled features or outliers can push a model toward high variance/overfitting.
- Cross-validation (Lecture 7) is the technique used to properly tune models **after** all preprocessing (Lectures 8 & 9) is done.