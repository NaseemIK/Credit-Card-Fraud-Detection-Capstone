# Credit Card Fraud Detection — Capstone Project

**Author:** Naseem I Kesingwala  
**Date:** December 2025  
**Email:** naseem.kesingwala@gmail.com

## Overview

This project implements a comprehensive machine learning solution for detecting fraudulent credit card transactions. As global banking fraud losses continue to escalate into billions of dollars, automated fraud detection has become critical for financial institutions. The project addresses the challenge of building reliable models on highly imbalanced datasets where fraud cases represent only ~0.17% of all transactions.

## Problem Statement

Develop a machine learning model that accurately classifies credit card transactions as fraudulent or legitimate, addressing severe class imbalance while maintaining high performance on both fraud detection and false positive minimization.

## Project Objectives

- Analyze anonymized credit card transaction data to identify fraud patterns
- Build and compare multiple machine learning models for fraud classification  
- Address class imbalance through resampling and algorithmic strategies
- Implement specialized techniques for imbalanced datasets to improve minority class detection
- Evaluate performance using appropriate metrics (ROC-AUC, Precision, Recall, F1-Score)
- Recommend the most effective model suitable for deployment in banking scenarios

## Dataset Information

- **Source:** Kaggle Credit Card Fraud Detection Dataset
- **Size:** 284,807 transactions
- **Fraud Cases:** 492 (0.172%)
- **Features:** 30 total
  - V1-V28: PCA-transformed features (confidentiality)
  - Time: Seconds elapsed since first transaction
  - Amount: Transaction value
- **Target:** Class (0 = Normal/Legitimate, 1 = Fraud)

## Methodology

### Algorithms Tested
- Logistic Regression
- Decision Tree  
- Random Forest
- Support Vector Machine (SVM)
- XGBoost

### Oversampling Techniques
- Random Oversampling
- SMOTE (Synthetic Minority Oversampling Technique)
- ADASYN (Adaptive Synthetic Sampling)

*Note: Random Forest and SVM were excluded from oversampling experiments due to computational constraints. KNN was not implemented due to its resource-intensive nature and limited relevance for fraud detection at scale.*

### Evaluation Metrics
- **ROC-AUC Score:** Primary metric for discriminative ability
- **F1-Score:** Balance between precision and recall
- **Precision:** Control of false positives
- **Recall:** Fraud detection rate

## Key Results

### Best Performing Models

**XGBoost with SMOTE (Recommended)**
- ROC-AUC: 99.16%
- F1-Score: 79.62%
- Optimal for balanced discriminative performance

**XGBoost with Random Oversampling**  
- ROC-AUC: 98.46%
- F1-Score: 89.50%
- Optimal for maximum fraud detection rate

### Key Findings

- **Superior Performance:** Achieved 99.16% ROC-AUC with XGBoost + SMOTE combination
- **Class Imbalance Handling:** Oversampling techniques significantly improved model effectiveness  
- **Algorithm Performance:** XGBoost consistently outperformed other algorithms across all conditions
- **Production Ready:** Both top models demonstrate deployment-ready performance for banking systems
- **Feature Importance:** V14, V4, and V8 identified as top discriminative PCA components

### Project Structure
```
Capstone/
├── Credit_Card_Fraud_Detection_Capstone.ipynb    # Main analysis (jupyter code) notebook
├── InputData/
│   └── creditcard.csv      # Dataset
└── README.md
```

## Requirements
- **Python:** 3.9+
- **Core Libraries:**
  - pandas
  - numpy
  - matplotlib
  - seaborn
- **Machine Learning Libraries:**
  - scikit-learn  *(for Logistic Regression, Decision Tree, Random Forest, and SVM)*
  - xgboost  *(for XGBoost model)*
- **Imbalanced Data Handling:**
  - imbalanced-learn  *(for SMOTE, ADASYN, and Random Oversampling)*

### Usage Instructions
1. Download dataset from Kaggle (mlg-ulb/creditcardfraud)
2. Place `creditcard.csv` in `InputData/` directory  
3. Open `Credit_Card_Fraud_Detection_Capstone.ipynb` and execute cells sequentially
4. Review model performance comparisons and results

### Reproducibility
- Fixed random seeds (RANDOM_STATE = 42)
- Consistent train-test splits
- Documented preprocessing steps

## Model Selection Guidelines

**Choose XGBoost with SMOTE when:**
- Overall discriminative performance is priority
- Balanced approach to false positives/negatives required
- System needs robust generalization capability

**Choose XGBoost with Random Oversampling when:**
- Maximizing fraud detection rate is critical
- Higher tolerance for false positives acceptable  
- Recall optimization is primary objective

## Business Impact

- **Real-time Detection:** Models suitable for production deployment
- **Cost Reduction:** Automated screening reduces manual review overhead
- **Risk Mitigation:** High recall minimizes missed fraud cases
- **Customer Experience:** Balanced precision reduces false alerts

## License
This capstone project is provided for educational and knowledge purposes only.  
It is not intended for commercial use or production deployment.  
Feel free to use, modify, and share for learning and improvisation.

## Contact

**Email:** naseem.kesingwala@gmail.com

---

*This project demonstrates practical application of machine learning for financial fraud detection, addressing real-world challenges in imbalanced classification and model deployment considerations.*