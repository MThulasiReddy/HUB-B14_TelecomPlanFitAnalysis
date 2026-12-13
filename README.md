# 📱 Telecom Plan Fit Analysis & Customer Retention Prediction

### Machine Learning-Based Telecom Customer Churn Prediction and Data Usage Forecasting

## 📌 Project Overview

Telecom Plan Fit Analysis is an end-to-end machine learning project developed to analyze telecom customer behaviour, identify potential customer churn, and predict future data consumption.

The project focuses on helping telecom service providers understand customer usage patterns, identify customers who may discontinue their services, and support better customer retention decisions.

Using historical customer data, the project applies data preprocessing, exploratory data analysis, feature engineering, classification, and regression techniques to generate meaningful insights and predictions.

The solution focuses on two major machine learning objectives:

1. **Customer Churn Prediction:** Predict whether a customer is likely to churn within the next 30 days.
2. **Next Month Data Usage Prediction:** Estimate the customer's data consumption for the following month.

The project also aims to support telecom businesses in identifying high-risk customers and prioritizing retention activities through data-driven analysis.

---

## 🎯 Business Problem

Telecom service providers face several challenges in maintaining customer satisfaction and reducing customer churn.

Some of the major challenges include:

- Customers switching to competing telecom providers.
- Unsuitable telecom plans based on customer usage.
- Changes in monthly data consumption.
- Customer dissatisfaction with existing services.
- Difficulty identifying customers who may churn.
- Lack of proactive customer retention strategies.

Without predictive analytics, telecom companies may identify customer dissatisfaction only after customers have decided to discontinue their services.

This project addresses these challenges by applying machine learning techniques to historical customer data and generating predictions that can support proactive business decisions.

## 🎯 Project Objectives

- Analyze telecom customer behaviour and usage patterns.
- Understand customer data consumption trends.
- Identify factors associated with customer churn.
- Predict customers who are likely to churn within the next 30 days.
- Forecast next month's customer data consumption.
- Compare multiple machine learning algorithms.
- Select suitable models based on validation performance.
- Identify high-risk customers for retention prioritization.
- Support data-driven telecom plan suitability decisions.
- Provide actionable insights for improving customer retention.

---

## 🏢 Business Use Case

**Use Case:** UC05 – Telecom Customer Plan Fit and Retention

**Company:** NovaLink Mobile (Fictional Telecom Provider)

NovaLink Mobile aims to identify customers who are likely to discontinue their telecom services and understand their future data consumption requirements.

The business requires a predictive system that can:

1. Identify potential churn customers.
2. Predict next month's data usage.
3. Prioritize customers who require retention attention.
4. Support telecom plan suitability analysis.
5. Help improve customer experience and retention.

### Business Targets

| Objective | Target Variable | ML Approach |
|---|---|---|
| Customer Churn Prediction | `churn_next_30d` | Classification |
| Next Month Data Usage Prediction | `next_month_data_gb` | Regression |

---

## 📊 Dataset Description

The project uses a telecom customer dataset containing historical customer usage information, service-related attributes, and churn indicators.

### Dataset Summary

| Description | Details |
|---|---:|
| Original Records | 600,000 |
| Exact Duplicate Records Removed | 7,200 |
| Records After Deduplication | 592,800 |
| Numerical Features | 12 |
| Categorical Features | 4 |
| Classification Target | `churn_next_30d` |
| Regression Target | `next_month_data_gb` |

### Target Variables

**1. Classification Target – `churn_next_30d`**

Predicts whether a customer is expected to discontinue their telecom service within the next 30 days.

- 1 – Customer is likely to churn.
- 0 – Customer is not likely to churn.

**2. Regression Target – `next_month_data_gb`**

Predicts the expected data consumption of a customer for the following month, measured in GB.

These two targets allow the business to understand both customer retention risk and future data consumption requirements.

---

## 🔄 Project Workflow

The project follows a structured end-to-end machine learning workflow.

1. Business Understanding
2. Dataset Loading
3. Data Inspection and Understanding
4. Data Cleaning and Validation
5. Duplicate Record Removal
6. Missing Value Analysis
7. Exploratory Data Analysis (EDA)
8. Feature Engineering
9. Feature Selection
10. Temporal Train, Validation and Test Splitting
11. Data Preprocessing
12. Classification Model Development
13. Regression Model Development
14. Model Evaluation and Comparison
15. Final Model Selection
16. Business Interpretation and Insights

---

## 🧹 Data Cleaning and Preprocessing

Data preprocessing is performed to ensure the dataset is suitable for machine learning.

The following activities are included:

- Inspecting dataset dimensions and data types.
- Identifying missing values.
- Removing exact duplicate records.
- Analyzing numerical and categorical features.
- Identifying outliers.
- Handling missing values appropriately.
- Encoding categorical variables.
- Scaling numerical features where required.
- Preparing separate target variables.
- Preventing data leakage during preprocessing.

Preprocessing transformations are fitted using training data only and subsequently applied to validation and testing data.

---

## 📈 Exploratory Data Analysis (EDA)

Exploratory Data Analysis is performed to understand customer behaviour and discover meaningful patterns within the telecom dataset.

### Key Analysis Areas

- Customer churn distribution.
- Customer data usage patterns.
- Monthly data consumption trends.
- Customer service and usage behaviour.
- Numerical feature distributions.
- Categorical feature distributions.
- Correlation between numerical variables.
- Relationships between customer attributes and churn.
- Identification of potential churn-related factors.

### Visualization Techniques

- Histograms
- Boxplots
- Countplots
- Bar charts
- Pie charts
- Correlation heatmaps
- Distribution plots

EDA helps identify important customer patterns and supports better feature selection and model development.

---

## ⏳ Train, Validation and Test Split

To maintain the chronological order of customer records and prevent future information from influencing past predictions, a time-based splitting strategy is used.

| Dataset | Time Period | Classification Records | Regression Records |
|---|---|---:|---:|
| Training | January – August | 372,602 | 371,727 |
| Validation | September – October | 104,830 | 104,706 |
| Testing | November – December | 105,144 | 104,897 |

The chronological splitting approach helps evaluate how the models perform on future customer records.

- **Training Set:** Used to train machine learning models.
- **Validation Set:** Used for model comparison and selection.
- **Testing Set:** Used for final unbiased model evaluation.

---

## 🤖 Machine Learning – Classification

### Customer Churn Prediction

The classification component predicts whether a telecom customer is likely to churn within the next 30 days.

The target variable is:

`churn_next_30d`

### Algorithms Implemented

**1. Logistic Regression**

- Used as a baseline classification algorithm.
- Estimates the probability of customer churn.
- Provides a simple and interpretable approach.

**2. Random Forest Classifier**

- Uses multiple decision trees for classification.
- Captures nonlinear relationships between customer features.
- Helps identify complex patterns in customer behaviour.

**3. Gradient Boosting Classifier**

- Builds decision trees sequentially.
- Learns from errors made by previous trees.
- Captures complex patterns and improves predictive performance.

### Classification Model Evaluation

The models are compared using the following metrics:

| Metric | Purpose |
|---|---|
| Accuracy | Measures overall correct predictions |
| Precision | Measures how many predicted churn customers actually churn |
| Recall | Measures how many actual churn customers are identified |
| F1-Score | Balances precision and recall |
| ROC-AUC | Measures the model's ability to distinguish between classes |
| PR-AUC | Evaluates precision-recall performance, especially useful for imbalanced data |

### Classification Model Selection

The final classification model is selected based on validation PR-AUC, with particular attention to identifying potential churn customers.

**Selected Classification Model:** To be finalized after the current Logistic Regression, Random Forest, and Gradient Boosting validation comparison.

The selected model will be evaluated on the untouched test dataset before being used in the final prediction workflow.

---

## 📉 Machine Learning – Regression

### Next Month Data Usage Prediction

The regression component predicts the expected data consumption of telecom customers for the following month.

The target variable is:

`next_month_data_gb`

### Algorithms Evaluated

**1. Same-as-This-Month Baseline**

- Uses the current month's data consumption as the prediction for the following month.
- Establishes a simple benchmark.
- Helps determine whether advanced machine learning models provide additional predictive value.

**2. Ridge Regression**

- Uses regularization to reduce overfitting.
- Identifies linear relationships between customer features and future data consumption.

**3. Gradient Boosting Regressor**

- Combines multiple decision trees.
- Captures nonlinear relationships.
- Learns complex customer usage patterns.

### Regression Model Evaluation

The models are evaluated using:

| Metric | Purpose |
|---|---|
| MAE | Measures average absolute prediction error |
| MSE | Measures average squared prediction error |
| RMSE | Measures prediction error while penalizing larger errors |
| R² Score | Measures the proportion of variance explained by the model |

### Regression Model Comparison

Validation results:

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Same-as-This-Month Baseline | 4.134 | 7.407 | 0.959 |
| Ridge Regression | 4.452 | 8.600 | 0.945 |
| Gradient Boosting Regressor | 4.269 | 7.982 | 0.952 |

### 🏆 Selected Regression Model

**Selected Model: Same-as-This-Month Baseline**

The baseline model achieved the best validation results among the evaluated approaches.

Reasons for selection:

- Lowest Mean Absolute Error (4.134).
- Lowest Root Mean Squared Error (7.407).
- Highest R² Score (0.959).
- Outperformed both Ridge Regression and Gradient Boosting Regressor on the validation dataset.

This indicates that the current month's data usage is already a strong predictor of next month's consumption, and the evaluated advanced regression models did not provide an improvement over the simple baseline.

---

## 🏆 Final Model Selection Summary

| Prediction Objective | Selected Model | Selection Criteria |
|---|---|---|
| Customer Churn Prediction | Pending current classification comparison | Validation PR-AUC |
| Next Month Data Usage | Same-as-This-Month Baseline | Lowest MAE and RMSE; highest R² |

The final models are selected independently for classification and regression because each prediction task has different objectives and evaluation metrics.

---

## 💼 Business Impact

The proposed solution aims to provide practical business value to telecom service providers.

### Customer Retention

- Identify customers who may discontinue their services.
- Help retention teams prioritize high-risk customers.
- Support proactive customer engagement.

### Telecom Plan Suitability

- Understand individual customer data consumption.
- Identify changes in usage patterns.
- Support better plan suitability decisions.

### Business Decision Support

- Reduce potential customer loss.
- Improve customer satisfaction.
- Support data-driven retention strategies.
- Improve understanding of future customer requirements.

### Retention Review Queue

The project also considers a limited review queue containing the top 8% of customers ranked by predicted churn risk.

This allows the business to prioritize customers for retention review instead of treating every customer equally.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Processing | Pandas, NumPy |
| Data Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Classification | Logistic Regression, Random Forest, Gradient Boosting |
| Regression | Ridge Regression, Gradient Boosting Regressor |
| Model Evaluation | Scikit-learn Metrics |
| Deep Learning | TensorFlow / Keras (if included in the final workflow) |
| Development Environment | Jupyter Notebook, Google Colab |
| Version Control | Git, GitHub |
| Application Framework | Streamlit (if included in the final deployment) |

---

## 📁 Project Structure

```text
HUB-B14_TelecomPlanFitAnalysis/
│
├── UC05_Streamlit_Deployment_Starter/
│   ├── app.py
│   ├── requirements.txt
│   ├── models/
│   └── data/
│
├── notebooks/
│   ├── data_inspection.ipynb
│   ├── exploratory_data_analysis.ipynb
│   ├── classification.ipynb
│   └── regression.ipynb
│
├── README.md
└── requirements.txt
```

*Update this illustrative structure to match the actual committed repository files.*

---

## ⚙️ Installation and Setup

### Step 1: Clone the Repository

```bash
git clone https://github.com/MThulasiReddy/HUB-B14_TelecomPlanFitAnalysis.git
```

### Step 2: Navigate to the Project Directory

```bash
cd HUB-B14_TelecomPlanFitAnalysis
```

### Step 3: Create a Virtual Environment

```bash
python -m venv venv
```

### Step 4: Activate the Virtual Environment

For Windows:

```bash
venv\Scripts\activate
```

### Step 5: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 6: Run the Application

If the Streamlit application is included:

```bash
streamlit run app.py
```

---

## 🔮 Future Enhancements

- Improve customer churn prediction performance.
- Explore additional classification algorithms.
- Implement hyperparameter optimization.
- Introduce explainable AI techniques.
- Develop personalized telecom plan recommendation strategies.
- Integrate real-time customer usage information.
- Develop interactive customer analytics dashboards.
- Monitor model performance over time.
- Introduce automated retention recommendations.
- Improve data consumption forecasting through additional feature engineering.

---

## 🏁 Conclusion

Telecom Plan Fit Analysis demonstrates the application of machine learning and data analytics to real-world telecom business challenges.

By combining customer churn classification and future data usage regression, the project provides two complementary perspectives on customer behaviour.

The classification component helps identify customers who may discontinue their services, while the regression component estimates future data consumption.

Through systematic data preprocessing, exploratory analysis, model comparison, and evaluation, the project aims to transform historical telecom data into meaningful business insights.

The ultimate objective is to support telecom service providers in improving customer retention, understanding customer requirements, and making informed business decisions.

---

## 👥 Team Information

| Detail | Information |
|---|---|
| Team ID | HUB-B14 |
| Project | Telecom Plan Fit Analysis |
| Use Case | UC05 – Telecom Customer Plan Fit and Retention |
| Organization | NovaLink Mobile (Fictional) |
| Project Domain | Machine Learning and Data Analytics |

**Developed as part of the HUB-B14 team project.**

⭐ If you find this project useful, consider giving the repository a star!
