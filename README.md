#  Bank Churn Prediction

A machine learning project that predicts which bank customers are likely to churn, enabling the bank to intervene early through personalised outreach before losing them.

---

##  Problem Statement

Customer churn is one of the most costly problems in retail banking. Once a customer leaves, the bank loses all future revenue from that relationship. The goal of this project is to build a model that identifies at-risk customers **before** they churn, giving the bank a window to act.

---

##  Repository Structure

```
bank-churn-prediction/
│
├── Bank_churn_prediction.ipynb   # Main notebook — full pipeline from raw data to final model
├── Bank_churn.csv                # Raw dataset
└── README.md
```

---

##  Dataset

The dataset contains **~31,000 bank customers** with the following features:

| Feature | Description |
|---|---|
| `creditscore` | Customer credit score |
| `age` | Customer age (contained multilingual typos — cleaned) |
| `tenure` | Number of years with the bank |
| `balance` | Account balance |
| `numofproducts` | Number of bank products subscribed |
| `hascrcard` | Whether the customer has a credit card |
| `isactivemember` | Whether the customer is an active member |
| `estimatedsalary` | Estimated annual salary |
| `rating` | Customer satisfaction rating (contained negative values — cleaned) |
| `geography:str,gender:str` | Combined column storing city and gender as a serialised string — parsed via regex |
| `exited` | **Target variable** — 1 if the customer churned, 0 otherwise |

**Class imbalance:** ~20% of customers are churners (minority class).

---

##  Project Pipeline

### 1. Data Cleaning
- Normalised column names
- Dropped identifier columns (`id`, `customerid`, `surname`) — no predictive value
- Fixed multilingual typos in `age` (e.g. *"twinty five"*, *" Jahre alt"*)
- Removed impossible age values (< 18 or ≥ 100)
- Dropped ~190 rows where `estimatedsalary` was encoded with a trailing `"k"` suffix
- Fixed negative values in `rating` using absolute value
- Parsed `gender` and `city` from the combined serialised column using regex
- Corrected country typo (`Gernay → Germany`)

### 2. EDA — Key Findings

| Feature | Finding |
|---|---|
| `age` | Churn increases significantly after age 35 |
| `numofproducts` | Strongest predictor — churn spikes dramatically at 3+ products |
| `balance` | Large portion of customers have zero balance |
| `isactivemember` | Strong negative correlation with churn |
| `gender` | Clear difference in churn rate between genders |
| `hascrcard` | **Dropped** — no meaningful difference in churn rate |
| `creditscore`, `rating`, `tenure`, `estimatedsalary` | Weak signals — retained as marginal contributors |

### 3. Feature Engineering

| Feature | Description | Motivation |
|---|---|---|
| `age_group` | Age bucketed into 5 life-stage categories | Captures non-linear age effect |
| `has_balance` | Binary flag: balance > 0 | Distinguishes active vs. dormant accounts |
| `high_products` | Binary flag: numofproducts ≥ 3 | Captures the churn spike at the 3-product threshold |

### 4. Preprocessing Pipeline

Built using `sklearn.pipeline` and `ColumnTransformer`:

| Group | Columns | Transformation |
|---|---|---|
| Numerical | creditscore, balance, age, estimatedsalary | Median imputation → StandardScaler |
| Binary | isactivemember, has_balance, high_products | Mode imputation |
| One-hot | gender, city | Mode imputation → OneHotEncoder |
| Ordinal | age_group | Mode imputation → OrdinalEncoder (ordered) |
| Fill-only | numofproducts, tenure | Median imputation |

### 5. Modelling

Compared 5 baseline classifiers. All models used `class_weight='balanced'` or `scale_pos_weight` to handle class imbalance:
- Logistic Regression
- Random Forest
- Extra Trees
- Gradient Boosting
- XGBoost  *(selected for fine-tuning)*

**Logistic Regression and XGBoost** emerged as the strongest candidates and were both fine-tuned using `GridSearchCV` with `recall` as the scoring metric.

**XGBoost was selected as the final model** — it outperformed Logistic Regression on the churn class across all metrics.

### 6. Threshold Selection

Instead of using the default threshold of 0.5, we used `precision_recall_curve` to automatically find the threshold that best balances:
- **Recall ≥ 90%** — catch as many churners as possible
- **Precision ≈ 0.50** — keep the false alarm rate at an acceptable level

**Selected threshold: 0.511**

---

##  Final Results

| Metric | No Churn (0) | Churn (1) |
|---|---|---|
| Precision | 0.94 | 0.44 |
| Recall | 0.71 | 0.85 |
| F1-Score | 0.81 | 0.58 |
| **Accuracy** | | **74%** |

The model correctly identifies **85% of all churners**, missing only 15%.

---

##  Business Recommendations

### Personalised Outreach
Every customer flagged by the model should receive a **personal outreach** — a call or message from the bank to check in. Depending on the situation:
- **If the customer has an issue** → identify and resolve it before they leave
- **If the customer is disengaged** → offer a tailored retention offer (better rate, loyalty reward, new product)

This is far more effective than either ignoring at-risk customers or sending mass generic offers to everyone.

### Product Portfolio Review
The data reveals that customers who subscribe to **3 or more products churn at a significantly higher rate**. This is a signal worth investigating. Possible causes include:
- Certain products not meeting expectations
- Customers feeling over-sold or overwhelmed
- Friction accumulating with more products

**Recommendation:** Conduct a dedicated review of how products are bundled and sold — particularly the products most associated with high-churn customers.

---

##  Tools & Libraries

- **Python 3**
- `pandas` — data manipulation
- `numpy` — numerical operations
- `matplotlib` & `seaborn` — visualisation
- `scikit-learn` — preprocessing, pipelines, model selection
- `xgboost` — final model

---
