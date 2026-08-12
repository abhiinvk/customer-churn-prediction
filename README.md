# 📊 Customer Churn Prediction

An end-to-end machine learning project that predicts whether a telecom customer is likely to churn and provides actionable business recommendations through an interactive Streamlit dashboard.

---

## 🎯 Project Overview

Customer churn is a major challenge for telecom companies because acquiring a new customer is often more expensive than retaining an existing one.

This project uses customer demographic, service, contract, and billing information to:

- Predict customer churn
- Estimate churn probability
- Identify high-risk customers
- Compare multiple machine learning models
- Explain model predictions using SHAP
- Provide business-oriented retention recommendations

The final model is deployed through an interactive Streamlit application.

---

## 💼 Business Problem

Telecom companies need to identify customers who are likely to leave their service before they actually churn.

The goal of this project is to build a machine learning system that can help the business:

1. Identify customers at risk of churn
2. Prioritize high-risk customers
3. Understand factors associated with churn
4. Support targeted customer retention strategies

---

## 🧠 Machine Learning Workflow

```text
Raw Customer Data
       ↓
Data Cleaning
       ↓
Exploratory Data Analysis
       ↓
Feature Engineering
       ↓
Train/Test Split
       ↓
Multiple ML Models
       ↓
Model Evaluation
       ↓
Random Forest Selection
       ↓
SHAP Explainability
       ↓
Model Serialization
       ↓
Streamlit Deployment