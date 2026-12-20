# Loan Approval Prediction — Data Mining Project

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Farouk41/Loan_Approval_Prediction/blob/main/Loan_Approval_Prediction.ipynb)
![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Classification%20%26%20Clustering-F7931E?logo=scikitlearn&logoColor=white)
![mlxtend](https://img.shields.io/badge/mlxtend-Apriori%20Rules-4B8BBE)

An end-to-end **Data Mining** project applied to loan application records to analyze applicant profiles, predict loan approval status, segment applicants into meaningful financial clusters, and discover high-confidence association rules behind lending decisions.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Dataset Description](#dataset-description)
- [Project Workflow](#project-workflow)
  - [1. Exploratory Data Analysis (EDA)](#1-exploratory-data-analysis-eda)
  - [2. Data Visualization](#2-data-visualization)
  - [3. Data Preprocessing](#3-data-preprocessing)
  - [4. K-Nearest Neighbors (KNN) Classification](#4-k-nearest-neighbors-knn-classification)
  - [5. K-Means Clustering](#5-k-means-clustering)
  - [6. Apriori Association Rule Mining](#6-apriori-association-rule-mining)
- [Key Results & Insights](#key-results--insights)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)

---

## Project Overview

Financial institutions receive large volumes of loan applications and need reliable, data-driven methods to evaluate credit risk and understand customer segments. This notebook walks through the complete data mining lifecycle across three core paradigms:

1. **Supervised Learning (`KNN`)** — Predict whether a loan application will be **Approved (`1`)** or **Rejected (`0`)**.
2. **Unsupervised Learning (`K-Means`)** — Segment applicants based on `ApplicantIncome` and `LoanAmount`.
3. **Association Rule Mining (`Apriori`)** — Uncover interpretable itemset rules linking applicant demographics, credit history, property area, and loan outcomes.

---

## Dataset Description

The dataset (`LoanApprovalPrediction.csv`) consists of **598 rows** and **13 columns**:

| Column | Type | Description | Missing Values |
| :--- | :--- | :--- | :---: |
| `Loan_ID` | Categorical (`object`) | Unique loan application identifier (dropped before modeling) | 0 |
| `Gender` | Categorical (`object`) | Applicant gender (`Male`: 487, `Female`: 111) | 0 |
| `Married` | Categorical (`object`) | Marital status (`Yes`: 388, `No`: 210) | 0 |
| `Dependents` | Numerical (`float64`) | Number of dependents (`0` – `3`) | 12 |
| `Education` | Categorical (`object`) | Education level (`Graduate`: 465, `Not Graduate`: 133) | 0 |
| `Self_Employed` | Categorical (`object`) | Self-employment status (`No` / `Yes`) | 0 |
| `ApplicantIncome` | Numerical (`int64`) | Primary applicant income (`150` – `81,000`) | 0 |
| `CoapplicantIncome` | Numerical (`float64`) | Co-applicant income (`0` – `41,667`) | 0 |
| `LoanAmount` | Numerical (`float64`) | Requested loan amount in thousands (`9` – `650`) | 21 |
| `Loan_Amount_Term` | Numerical (`float64`) | Term of loan in months (`12` – `480`, median `360`) | 14 |
| `Credit_History` | Binary (`float64`) | Credit history meets guidelines (`1.0` = Good, `0.0` = Bad) | 49 |
| `Property_Area` | Categorical (`object`) | Property category (`Semiurban`: 225, `Urban`: 198, `Rural`: 175) | 0 |
| `Loan_Status` | Target (`object`) | Loan approval status (`Y`: 411 [68.7%], `N`: 187 [31.3%]) | 0 |

---

## Project Workflow

```mermaid
flowchart LR
    A["1. Load Dataset (598 x 13)"] --> B["2. EDA & 3. Visualization"]
    B --> C["4. Preprocessing (Impute, IQR, Encode, Scale)"]
    C --> D["5. KNN Classifier (5-Fold CV, K=19)"]
    C --> E["6. K-Means Clustering (Elbow Method, K=3)"]
    C --> F["7. Apriori Rules (Support >= 0.10, Conf >= 0.70)"]
```

### 1. Exploratory Data Analysis (EDA)
- Inspected dataset dimensions, data types, missing value counts (`96` total missing cells across 4 features), and summary statistics.
- Analyzed categorical value counts and grouped numerical means by `Loan_Status`.
- Identified **`Credit_History`** early as the strongest differentiator between approved loans (mean `0.98`) and rejected loans (mean `0.55`).

### 2. Data Visualization
- **Count Plot & Pie Chart:** Target class distribution (`68.7%` Approved vs. `31.3%` Rejected).
- **Histograms with KDE:** Right-skewed distributions observed in `ApplicantIncome`, `CoapplicantIncome`, and `LoanAmount`.
- **Box Plots:** Visualized numerical spreads and extreme upper-tail outliers across `Loan_Status`.
- **Categorical & Relational Plots:** Ordered count plot by `Property_Area`, grouped bar chart of average `LoanAmount` by `Education` & `Loan_Status`, scatter plot with linear regression trendline (`ApplicantIncome` vs. `LoanAmount`), and a numeric **Correlation Heatmap**.

### 3. Data Preprocessing
- **Missing Value Imputation:**
  - Continuous features (`LoanAmount`, `Loan_Amount_Term`) imputed using the **median**.
  - Discrete/binary features (`Dependents`, `Credit_History`) imputed using the **mode**.
- **Identifier & Duplicate Removal:** Dropped `Loan_ID` and verified `0` duplicate records (`598 × 12`).
- **Outlier Handling (IQR Winsorization):** Clipped values outside `[Q1 - 1.5 × IQR, Q3 + 1.5 × IQR]` for:
  - `ApplicantIncome` (`48` outliers capped at `10,048.8`)
  - `CoapplicantIncome` (`18` outliers capped at `5,810.0`)
  - `LoanAmount` (`43` outliers clipped to `[4.8, 258.8]`)
- **Categorical Encoding:** Binary label mapping for `Gender`, `Married`, `Education`, `Self_Employed`, and `Loan_Status`, plus one-hot encoding (`drop_first=True`) for `Property_Area` (resulting in `12` predictor features).
- **Stratified Split & Feature Scaling:** 80/20 stratified train-test split (`478` train / `120` test, `random_state=42`) with `StandardScaler` fitted exclusively on `X_train` to prevent data leakage.

### 4. K-Nearest Neighbors (KNN) Classification
- Tuned `n_neighbors` over odd values `K ∈ {1, 3, 5, ..., 19}` using **5-Fold Cross-Validation** on the scaled training set.
- Selected optimal **`K = 19`** (mean CV Accuracy = **80.12%**).
- Evaluated on the held-out test set (`120` samples) using Accuracy, Precision, Recall, F1-Score, Classification Report, and Confusion Matrix.

### 5. K-Means Clustering
- Standardized `ApplicantIncome` and `LoanAmount` using `StandardScaler`.
- Applied the **Elbow Method** across `K = 1..10` (measuring within-cluster inertia) and selected **`K = 3`** clusters.
- Inverse-transformed cluster centroids back to original currency units and plotted the 3 applicant segments.

### 6. Apriori Association Rule Mining
- Converted records into categorical transactions (`Gender`, `Married`, `Education`, `Credit_Good`/`Credit_Bad`, `Property_Area`, and `Loan_Approved`/`Loan_Rejected`) using `TransactionEncoder`.
- Mined frequent itemsets with `min_support = 0.10` and filtered strong association rules with `confidence ≥ 0.70` and `lift > 1.2`.
- Visualized all discovered rules on a Support vs. Confidence scatter plot encoded by **Lift**.

---

## Key Results & Insights

### KNN Test Set Performance (`K = 19`)

| Metric | Score |
| :--- | :---: |
| **Accuracy** | **80.83%** |
| **Precision** | **79.21%** |
| **Recall** | **97.56%** |
| **F1-Score** | **87.43%** |

### Top Discovered Association Rules (Apriori)

| Antecedents | Consequents | Support | Confidence | Lift |
| :--- | :--- | :---: | :---: | :---: |
| `{Credit_Bad}` | `{Loan_Rejected}` | `0.1321` | `91.86%` | `2.94` |
| `{Credit_Bad, Gender_Male}` | `{Loan_Rejected}` | `0.1054` | `91.30%` | `2.92` |
| `{Graduate, Married_Yes, Credit_Good, Area_Urban}` | `{Gender_Male, Loan_Approved}` | `0.1171` | `79.55%` | `1.41` |
| `{Married_Yes, Credit_Good, Area_Urban}` | `{Loan_Approved, Gender_Male}` | `0.1455` | `79.09%` | `1.40` |

**Core Takeaway:** Across EDA, supervised classification, and association rule mining, **`Credit_History`** consistently emerges as the single strongest determinant of loan approval—applicants without a qualifying credit history (`Credit_Bad`) face a **91.86%** rejection rate (`Lift = 2.94`).

---

## Tech Stack

- **Language:** Python 3
- **Data Manipulation:** `pandas`, `numpy`
- **Data Visualization:** `matplotlib`, `seaborn`
- **Machine Learning:** `scikit-learn` (`KNeighborsClassifier`, `KMeans`, `StandardScaler`, `train_test_split`, `cross_val_score`)
- **Association Rule Mining:** `mlxtend` (`TransactionEncoder`, `apriori`, `association_rules`)
- **Environment:** Google Colab / Jupyter Notebook

---

## Project Structure

```text
Loan_Approval_Prediction/
├── Loan_Approval_Prediction.ipynb   # Main Jupyter / Colab notebook
├── LoanApprovalPrediction.csv       # Dataset (598 rows × 13 columns)
└── README.md                        # Project documentation
```

---

## Getting Started

### Option 1: Run on Google Colab
1. Click the **Open in Colab** badge at the top of this README (or open [Loan_Approval_Prediction.ipynb](https://colab.research.google.com/github/Farouk41/Loan_Approval_Prediction/blob/main/Loan_Approval_Prediction.ipynb)).
2. Upload `LoanApprovalPrediction.csv` to the Colab runtime session directory.
3. Run all cells sequentially (`Runtime` → `Run all`).

### Option 2: Run Locally
1. Clone the repository and navigate to the project folder:
   ```bash
   git clone https://github.com/Farouk41/Loan_Approval_Prediction.git
   cd Loan_Approval_Prediction
   ```
2. Install the required Python packages:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn mlxtend jupyter
   ```
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Loan_Approval_Prediction.ipynb
   ```
