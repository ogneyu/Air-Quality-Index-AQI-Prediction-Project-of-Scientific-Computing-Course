# AQI Prediction Using Linear Regression

> Predicting Air Quality Index (AQI) from air pollution measurements using Linear Regression and Gradient Descent.

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)](https://jupyter.org/)
[![NumPy](https://img.shields.io/badge/NumPy-Scientific%20Computing-013243?logo=numpy)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Data%20Processing-150458?logo=pandas)](https://pandas.pydata.org/)
[![Scikit--learn](https://img.shields.io/badge/Scikit--learn-Machine%20Learning-F7931E?logo=scikit-learn)](https://scikit-learn.org/)

---

## Overview

Air pollution is an important environmental and public health issue, particularly in urban areas. The Air Quality Index (AQI) provides a numerical representation of air quality based on measured pollutant concentrations.

This project investigates the prediction of AQI from air pollution measurements, focusing on **PM2.5, PM10, and NO₂** concentrations.

Instead of relying entirely on a pre-built regression estimator, the project implements a **Linear Regression model trained using Gradient Descent** to study how model parameters are learned and how preprocessing techniques affect the optimization process.

The project also investigates the impact of **Polynomial Feature Engineering** and **StandardScaler normalization** on model performance and Gradient Descent convergence.

---

## Objectives

The main objectives of this project are:

- Build a Linear Regression model for AQI prediction.
- Implement parameter optimization using Gradient Descent.
- Understand how model parameters are updated during training.
- Apply data preprocessing techniques to environmental data.
- Generate second-order polynomial interaction features.
- Standardize input features before Gradient Descent optimization.
- Compare model behavior with and without feature scaling.
- Evaluate model performance using standard regression metrics.
- Visualize the training process and prediction results.

---

## Methodology

The overall workflow of the project is:

```text
                OpenAQ Data
                     │
                     ▼
          PM2.5 / PM10 / NO₂
                     │
                     ▼
              Data Cleaning
                     │
                     ▼
            AQI Label Calculation
              (US EPA Standard)
                     │
                     ▼
             Train / Test Split
                  80 / 20
                     │
                     ▼
          Polynomial Features
             (Degree = 2)
                     │
                     ▼
             Feature Scaling
             StandardScaler
                     │
                     ▼
         Linear Regression Model
                     │
                     ▼
             Gradient Descent
                     │
                     ▼
               AQI Prediction
                     │
          ┌──────────┼──────────┐
          ▼          ▼          ▼
         MSE        MAE        RMSE
                     │
                     ▼
                     R²
