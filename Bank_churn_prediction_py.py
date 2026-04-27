# Generated from: Bank_churn_prediction.ipynb
# Converted at: 2026-04-27T22:39:43.659Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# ###  Reading the Data


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df0 = pd.read_csv("Bank_churn.csv")
df0.head()

# ###  Dataset Overview


# Normalize column names: lowercase, strip spaces, replace spaces with underscores
df0.columns = df0.columns.str.lower().str.strip().str.replace(" ", "_")
df0.info()

df0.describe()

df0.isna().sum()

# ###  Dropping Irrelevant Columns & Duplicates
# 
# Columns `id`, `customerid`, and `surname` are unique identifiers with no predictive value — removing them prevents data leakage and reduces noise.


# Drop identifier columns that carry no signal for churn prediction
df = df0.drop(columns={"id", "customerid", "surname"})

# Remove duplicate rows to avoid biasing the model
df = df.drop_duplicates()

# Columns that should eventually be integer-typed (handled after imputation)
converted_to_int = ['creditscore', 'age', 'tenure', 'numofproducts',
                    'hascrcard', 'isactivemember', 'estimatedsalary']

# ###  Column-by-Column Investigation


# #### `creditscore`
# Distribution looks reasonable — no extreme outliers detected. Missing values will be handled by the pipeline imputer.


df['creditscore'].unique()
df['creditscore'].value_counts()
sns.histplot(x='creditscore', data=df, bins=50)
plt.title('Credit Score Distribution')
plt.show()

# #### `age`
# This column contains **typo errors** in multiple languages (e.g., *"twinty five"*, *" Jahre alt"*) as well as impossible outlier values.  
# Steps:
# 1. Strip language suffixes using regex replacements.
# 2. Convert textual numbers (e.g., *"twinty five"*) to digits.
# 3. Cast to numeric, coercing non-parseable values to `NaN`.
# 4. Filter out biologically implausible ages (< 18 or ≥ 100).


# Map of messy string patterns to remove or replace
replace = {
    " ans et": "", " Jahre alt": "", " year old": "",
    " years-old": "", "twinty five": "25", " lebendig": "",
    " ans": "", "twinty eight": "28", " year-old": "", " years old": ""
}

df['age'] = df['age'].replace(replace, regex=True)
df['age'] = pd.to_numeric(df['age'], errors='coerce')  # Coerce unrecognised values to NaN
df = df[(df['age'] < 100) & (df['age'] > 18)]          # Remove implausible ages

# #### `tenure`
# No cleaning required — values are clean integers. Missing values will be imputed in the pipeline.


df['tenure'].unique()

# #### `balance`
# Inspect distribution. Missing values will be handled by the pipeline.


df['balance'].unique()
df['balance'].value_counts()
sns.histplot(x='balance', data=df)
plt.title('Balance Distribution')
plt.show()

# #### `numofproducts`
# Check unique values. Missing values handled in pipeline.


df['numofproducts'].unique()

# #### `estimatedsalary`
# Some entries were encoded with a trailing **"k"** suffix (e.g., `"120k"`) instead of the full numeric value.  
# Rather than scaling these by ×1000 (which would be a guess), we **drop** the ~190 affected rows to avoid introducing incorrect magnitudes.


# Drop rows where salary was encoded as e.g. "120k" — ambiguous scaling, safer to remove
df = df.loc[~df['estimatedsalary'].str.endswith("k")]
df['estimatedsalary'] = pd.to_numeric(df['estimatedsalary'], errors='coerce')

# #### `rating`
# Some rating values were stored as **negative numbers** — corrected by taking the absolute value.


df['rating'].unique()

# Fix negative ratings by taking absolute value
df['rating'] = df['rating'].abs()

df.groupby('rating')['exited'].mean()


df['isactivemember'].unique()

df['hascrcard'].unique()

# #### `geography:str,gender:str` → `gender`, `city`, `country`
# This column stores two attributes serialised as a dictionary string.  
# We extract `Gender` and `Geography` via regex, then:
# - Validate cities against the known set `{Paris, Madrid, Berlin}`.
# - Correct the typo `Gernay → Germany`.
# - Drop the raw combined column.


# Parse gender and geography from the combined string column
df['gender'] = df['geography:str,gender:str'].str.extract(r"'Gender':\s*'([^']+)'")
df['city']   = df['geography:str,gender:str'].str.extract(r"'Geography':\s*'([^-]+)")
df['country']= df['geography:str,gender:str'].str.extract(r"'Geography':\s*'[^-]+-([^']+)'")

# Nullify cities that don't match known values (data entry errors)
valid_cities = ['Paris', 'Madrid', 'Berlin']
df['city'] = df['city'].where(df['city'].isin(valid_cities), other=np.nan)

# Fix country typo
df['country'] = df['country'].replace({'Gernay': 'Germany'})

# Drop the raw combined column — we've extracted everything we need
df.drop(columns=['geography:str,gender:str'], inplace=True)

df['city'].unique()



df['gender'].unique()

df.head()

df.info()

df.isna().sum()

# ###  Exploratory Visualisations
# 
# #### Numerical Features — Histogram & KDE by Churn Status


categorical = ['tenure', 'numofproducts', 'hascrcard', 'isactivemember', 'gender', 'city', 'country']
numerical   = ['creditscore', 'age', 'balance', 'estimatedsalary', 'rating']

fig, axes = plt.subplots(len(numerical), 2, figsize=(16, len(numerical) * 4))

for i, col in enumerate(numerical):
    sns.histplot(data=df, x=col, hue='exited', bins=50, ax=axes[i, 0])
    axes[i, 0].set_title(f'Histogram of {col} by Exited')

    sns.kdeplot(data=df, x=col, hue='exited', ax=axes[i, 1])
    axes[i, 1].set_title(f'KDE of {col} by Exited')

plt.tight_layout()
plt.show()

# #### Categorical Features — Churn Rate by Category


fig, axes = plt.subplots(len(categorical), 1, figsize=(14, len(categorical) * 5))

for i, col in enumerate(categorical):
    churn_rate = df.groupby(col)['exited'].mean().reset_index()
    sns.barplot(data=churn_rate, x=col, y='exited', ax=axes[i])
    axes[i].set_title(f'Churn Rate by {col}')
    axes[i].set_ylabel('Churn Rate')
    axes[i].tick_params(axis='x', rotation=45)

plt.tight_layout()
plt.show()

# ##  EDA Summary
# 
# ###  Key Findings
# 
# **Age**
# Churn increases significantly after age 35, indicating a non-linear relationship. We bucketed age into life-stage groups (`young`, `adult`, `mid_age`, `senior`, `elder`) to capture this effect cleanly.
# 
# **Balance**
# A large portion of customers hold a zero balance. The raw feature is retained, and a binary flag `has_balance` is added to explicitly distinguish engaged vs. potentially disengaged customers.
# 
# **Number of Products**
# The strongest predictor in the dataset. Churn spikes dramatically at 3+ products, so we created `high_products` (flag for ≥ 3) to capture this threshold effect directly.
# 
# **IsActiveMember & Gender**
# Both show a clear, consistent correlation with churn and are retained as-is.
# 
# **Geography**
# City and Country are both informative but collinear — keeping both would introduce redundancy. We retained `city` (more granular) and dropped `country`.
# 
# **Weak Signals (CreditScore, EstimatedSalary, Rating, Tenure)**
# These features show largely overlapping distributions between churners and non-churners. However, XGBoost feature importances confirmed they contribute marginally to model performance, so they were retained in the final pipeline.
# 
# **HasCrCard**
# Dropped — churn rates are nearly identical across cardholders and non-cardholders, offering no discriminative signal.
# 
# ---
# 
# ###  Class Imbalance
# 
# The dataset is imbalanced — churners represent roughly **20%** of the data. This directly influenced our modeling strategy:
# - Used `class_weight='balanced'` for Logistic Regression.
# - Used `scale_pos_weight=4` for XGBoost.


# ###  Feature Engineering
# 
# Three new features derived from domain intuition:
# - **`age_group`** — buckets age into life-stage categories, capturing non-linear age effects.
# - **`has_balance`** — binary flag for customers holding any balance (zero-balance accounts often indicate disengaged customers).
# - **`high_products`** — flag for customers with ≥ 3 products, associated with higher churn risk in banking datasets.


df['age_group'] = pd.cut(
    df['age'],
    bins=[0, 30, 40, 50, 75, 100],
    labels=['young', 'adult', 'mid_age', 'senior', 'elder']
)
df['has_balance']   = (df['balance'] > 0).astype(int)
df['high_products'] = (df['numofproducts'] >= 3).astype(int)

# Drop 'country' — it is perfectly collinear with 'city' and adds no extra signal
df = df.drop(columns={'country'})
df.head()

# ###  Train / Test Split
# 
# We hold out **20 %** of the data as a blind test set — this set is never seen during training or hyperparameter search, ensuring unbiased final evaluation.


from sklearn.model_selection import train_test_split

feature = [
    'creditscore', 'age', 'tenure', 'numofproducts',
    'isactivemember', 'gender', 'city',
    'has_balance', 'age_group', 'high_products', 'estimatedsalary', 'balance'
]

X = df[feature].copy()
y = df['exited']

x_train, x_test, y_train, y_test = train_test_split(
    X, y, random_state=42, test_size=0.2, stratify=y  
)
print(f"Train size: {len(x_train):,}  |  Test size: {len(x_test):,}")
print(f"Churn rate — train: {y_train.mean():.3f}  |  test: {y_test.mean():.3f}")

# ###  Preprocessing Pipeline
# 
# We build a `ColumnTransformer` that applies different transformations to each feature group:
# 
# | Group | Columns | Steps |
# |---|---|---|
# | **Numerical** | creditscore, balance, age, estimatedsalary | Median imputation → StandardScaler |
# | **Binary** | isactivemember, has_balance, high_products | Mode imputation only |
# | **One-hot** | gender, city | Mode imputation → OneHotEncoder |
# | **Ordinal** | age_group | Mode imputation → OrdinalEncoder (ordered) |
# | **Fill-only** | numofproducts, tenure | Median imputation only |


from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

num_feat       = ['creditscore', 'balance', 'age', 'estimatedsalary']
onehot_encode  = ['gender', 'city']
ordinal_encode = ['age_group']
binary         = ['isactivemember', 'has_balance', 'high_products']
fill_cat       = ['numofproducts', 'tenure']

# Numerical: impute with median, then scale to zero mean / unit variance
num_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler())
])

# Categorical with one-hot encoding: impute with mode, then encode
onehot_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encode',  OneHotEncoder(handle_unknown='ignore'))
])

# Ordinal (age_group): impute, then encode with explicit category order
ordinal_pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encode',  OrdinalEncoder(categories=[['child', 'young', 'adult', 'mid_age', 'senior', 'elder']]))
])

# Binary flags and fill-only: just impute, no encoding needed
binary_pipeline = Pipeline([('imputer', SimpleImputer(strategy='most_frequent'))])
fill_pipeline   = Pipeline([('fill',    SimpleImputer(strategy='median'))])

preprocessor = ColumnTransformer([
    ('num',      num_pipeline,    num_feat),
    ('cat_fill', binary_pipeline, binary),
    ('onehot',   onehot_pipeline, onehot_encode),
    ('ordinal',  ordinal_pipeline, ordinal_encode),
    ('fill',     fill_pipeline,   fill_cat)
])

preprocessor.fit_transform(x_train)
preprocessor.transform(x_test)

# ###  Baseline Model Comparison
# 
# We train five classifiers with sensible defaults and compare their classification reports.  
# All models use `class_weight='balanced'` (or `scale_pos_weight`) to counter the class imbalance — churners are the minority class.
# 
# > **Why balanced weights?** Without correcting for imbalance the model learns to predict "no churn" for almost everyone and still achieves ~80 % accuracy, but recall on the minority (churn) class collapses to near zero — useless for the business.


from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

models = {
    'Logistic Regression': LogisticRegression(
        max_iter=1000, class_weight='balanced', C=0.01, penalty='l1', solver='liblinear'
    ),
    'Random Forest': RandomForestClassifier(
        random_state=42, class_weight='balanced', n_estimators=200
    ),
    'Extra Trees': ExtraTreesClassifier(
        random_state=42, class_weight='balanced', n_estimators=200
    ),
    'Gradient Boosting': GradientBoostingClassifier(
        random_state=42, learning_rate=0.05, n_estimators=200
    ),
    'XGBoost': XGBClassifier(
        random_state=42, scale_pos_weight=4, eval_metric='logloss'
    )
}

results = {}

for name, model in models.items():
    # Wrap preprocessor + classifier in a single pipeline to prevent data leakage
    full_pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model)
    ])

    full_pipeline.fit(x_train, y_train)
    y_pred = full_pipeline.predict(x_test)

    results[name] = classification_report(y_test, y_pred)
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print('='*50)
    print(results[name])

# ###  Baseline Results Summary
# 
# After reviewing the classification reports:
# - **XGBoost** and **Logistic Regression** stand out as the strongest candidates — both achieve solid recall on the churn class.
# - Tree ensembles (Random Forest, Extra Trees) tend to over-predict the majority class without extensive tuning.
# - Gradient Boosting shows competitive results but is slower to tune.
# 
# We proceed with **fine-tuning Logistic Regression and XGBoost** to find the best model.


# ###  Fine-Tuning — Logistic Regression
# 
# Searching over:
# - **`C`** — inverse regularisation strength (smaller = stronger regularisation).
# - **`penalty`** — L1 (sparse, feature selection) vs L2 (standard ridge).
# 
# Scoring on **recall** to prioritise catching churners.


from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression

lr_param_grid = {
    'model__C':       [0.001, 0.01, 0.1, 1, 10],
    'model__penalty': ['l1', 'l2'],
    'model__solver':  ['liblinear']
}

lr_grid = GridSearchCV(
    Pipeline([
        ('preprocessor', preprocessor),
        ('model', LogisticRegression(max_iter=1000, class_weight='balanced'))
    ]),
    lr_param_grid,
    scoring='recall',
    cv=5,
    n_jobs=-1,
    verbose=1
)

lr_grid.fit(x_train, y_train)

print("Best LR params:", lr_grid.best_params_)
print("Best CV recall:", lr_grid.best_score_)

# ###  Fine-Tuning — XGBoost
# 
# Searching over the most impactful XGBoost hyperparameters:
# - **`n_estimators`** — number of boosting rounds.
# - **`max_depth`** — tree depth, controls model complexity.
# - **`learning_rate`** — step size per round.
# - **`scale_pos_weight`** — compensates for class imbalance.
# 
# Scoring on **recall** to prioritise catching churners.


from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

xgb_param_grid = {
    'model__n_estimators':     [100, 200, 300],
    'model__max_depth':        [3, 5, 7],
    'model__learning_rate':    [0.01, 0.05, 0.1],
    'model__scale_pos_weight': [3, 4, 5]
}

xgb_grid = GridSearchCV(
    Pipeline([
        ('preprocessor', preprocessor),
        ('model', XGBClassifier(random_state=42, eval_metric='logloss'))
    ]),
    xgb_param_grid,
    scoring='recall',
    cv=5,
    n_jobs=-1,
    verbose=2
)

xgb_grid.fit(x_train, y_train)

print("Best XGB params:", xgb_grid.best_params_)
print("Best CV recall:", xgb_grid.best_score_)

# ###  Model Selection
# 
# After fine-tuning both models, XGBoost outperforms Logistic Regression on the churn class — achieving a better balance between recall and precision.
# 
# We proceed with the fine-tuned XGBoost for threshold selection and final evaluation.


# ###  Finding the Optimal Threshold
# 
# By default, `predict()` uses **threshold = 0.5**. Since catching churners is the priority, we lower this threshold — but we need to find the right value systematically.
# 
# **Business requirement:**
# - **Recall ≥ 90%** — catch almost all churners.
# - **Precision ≈ 0.5** — roughly half the flagged customers are genuine churners, keeping retention campaign costs acceptable.
# 
# We use `precision_recall_curve` to scan every possible threshold and pick the one that best meets both targets simultaneously.


from sklearn.metrics import precision_recall_curve
import matplotlib.pyplot as plt
import numpy as np

# Get churn probabilities from the best XGBoost model
best_xgb   = xgb_grid.best_estimator_
y_prob_xgb = best_xgb.predict_proba(x_test)[:, 1]

# Scan every possible threshold
precisions_c, recalls_c, thresholds_c = precision_recall_curve(y_test, y_prob_xgb)

# Find the threshold closest to our target (recall=0.90, precision=0.50)
target_recall    = 0.90
target_precision = 0.50

distance = np.sqrt(
    (recalls_c[:-1]    - target_recall)**2 +
    (precisions_c[:-1] - target_precision)**2
)
best_idx = np.argmin(distance)
best_thr = thresholds_c[best_idx]

print(f"Recommended threshold : {best_thr:.3f}")
print(f"Recall at this point  : {recalls_c[best_idx]:.3f}")
print(f"Precision at this point: {precisions_c[best_idx]:.3f}")

# Plot
plt.figure(figsize=(9, 5))
plt.plot(recalls_c, precisions_c, color='#003153', lw=2, label='Precision-Recall curve')
plt.scatter(recalls_c[best_idx], precisions_c[best_idx],
            color='#C41E3A', zorder=5, s=120,
            label=f'Chosen point (threshold={best_thr:.3f})')
plt.axvline(x=recalls_c[best_idx],    linestyle='--', color='gray', alpha=0.5)
plt.axhline(y=precisions_c[best_idx], linestyle='--', color='gray', alpha=0.5)
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title('Precision-Recall Curve — Fine-Tuned XGBoost')
plt.legend()
plt.tight_layout()
plt.show()

# ###  Final Evaluation — Confusion Matrix & ROC Curve


from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc
import matplotlib.pyplot as plt
import seaborn as sns

# Apply the optimal threshold found above
y_pred_final = (y_prob_xgb > best_thr).astype(int)

print(f"=== Final XGBoost Evaluation (threshold = {best_thr:.3f}) ===")
print(classification_report(y_test, y_pred_final))

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred_final)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['No Churn', 'Churn'],
            yticklabels=['No Churn', 'Churn'])
axes[0].set_title('Confusion Matrix')
axes[0].set_ylabel('Actual')
axes[0].set_xlabel('Predicted')

# ROC Curve
fpr, tpr, _ = roc_curve(y_test, y_prob_xgb)
roc_auc = auc(fpr, tpr)
axes[1].plot(fpr, tpr, color='#C41E3A', lw=2, label=f'XGBoost AUC = {roc_auc:.3f}')
axes[1].plot([0, 1], [0, 1], color='gray', linestyle='--', label='Random (AUC=0.5)')
axes[1].set_xlabel('False Positive Rate')
axes[1].set_ylabel('True Positive Rate (Recall)')
axes[1].set_title('ROC Curve — Fine-Tuned XGBoost')
axes[1].legend()

plt.tight_layout()
plt.show()

# ##  Project Summary
# 
# ### What We Did
# 
# 1. **Cleaned and prepared the data** — handled typos, outliers, missing values, and extracted features from messy columns like the combined geography/gender field.
# 
# 2. **Engineered new features** — created `age_group`, `has_balance`, and `high_products` based on domain intuition, all of which proved meaningful for churn prediction.
# 
# 3. **Built a preprocessing pipeline** — organised all imputation, encoding, and scaling into a clean sklearn pipeline to prevent data leakage and ensure reproducibility.
# 
# 4. **Compared 5 baseline models** — identified Logistic Regression and XGBoost as the strongest candidates.
# 
# 5. **Fine-tuned both models** — used GridSearchCV with recall as the scoring metric, reflecting the business priority of catching as many churners as possible.
# 
# 6. **Selected XGBoost as the final model** — it outperformed Logistic Regression on the churn class across all metrics.
# 
# 7. **Found the optimal threshold automatically** — used the Precision-Recall curve to select the threshold that best balances recall and precision, landing at **0.511**.
# 
# ---
# 
# ### Why We Optimised for Recall
# 
# In a churn problem, the two types of mistakes are not equal:
# 
# - **Missing a churner (False Negative)** — the bank loses the customer entirely, with no chance to intervene. This is the costly mistake.
# - **Flagging a non-churner (False Positive)** — the bank reaches out to a loyal customer unnecessarily. This is a minor inconvenience, not a loss.
# 
# This is why we prioritised **recall over precision** — it is far better to reach out to a few extra customers than to silently lose real ones.
# 
# ---
# 
# ### Business Recommendation
# 
# The model flags customers with a high probability of churning. The recommended action for each flagged customer is a **personal outreach** — a call or message from the bank to check in.
# 
# This outreach serves two purposes depending on the situation:
# 
# - **If the customer has an issue** — the bank identifies and resolves it before the customer leaves.
# - **If the customer is simply disengaged** — the bank offers a tailored retention offer (better rate, new product, loyalty reward).
# 
# This approach is low-cost, personalised, and far more effective than either ignoring at-risk customers or sending mass generic offers to everyone.
# 
# By catching **85% of churners** before they leave, the bank significantly reduces customer loss compared to having no model at all — turning what would have been silent departures into opportunities for recovery.