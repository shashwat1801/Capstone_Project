# Road Accident Severity and Safety Hotspot Analyzer
> **Machine Learning-Based Decision Support System for Predicting Road Accident Severity and Identifying High-Risk Accident Hotspots**

---
# PROJECT OVERVIEW
Road traffic accidents are one of the leading causes of injuries and fatalities worldwide, affecting millions of people every year. Understanding the factors that contribute to accident severity is essential for improving road safety, optimizing emergency response, and supporting better transportation planning.

This project presents a **Machine Learning-based Road Accident Severity and Safety Hotspot Analyzer** that leverages historical accident records to predict accident severity while identifying accident-prone locations and high-risk driving conditions.

By combining **Data Preprocessing**, **Exploratory Data Analysis (EDA)**, **Machine Learning**, and **Hotspot Analysis**, the project transforms raw accident data into meaningful insights that can support authorities, researchers, and transportation planners in making data-driven decisions.

---
# PROJECT OBJECTIVES
The primary objectives of this project are:

* Predict accident severity using Machine Learning.
* Identify accident-prone locations through hotspot analysis.
* Analyze the major causes contributing to road accidents.
* Study the impact of weather, road conditions, and driver-related factors.
* Generate meaningful visualizations for better decision-making.
* Provide actionable recommendations to improve road safety.

---
# REAL-WORLD APPLICATIONS
This project can support various stakeholders involved in transportation and public safety, including:

* Traffic Police Departments
* Government Road Safety Authorities
* Emergency Response Teams
* Highway Management Authorities
* Smart City Initiatives
* Transportation Researchers

Potential applications include:

* Accident risk assessment
* Road infrastructure planning
* Traffic safety monitoring
* Identification of accident hotspots
* Resource allocation for emergency services
* Road safety awareness programs

---
# DATASET INFORMATION
**Dataset Name**

Road Accident Severity Dataset

**Source**

Kaggle – Road Accident Severity Dataset

**Dataset Summary**

| Attribute         | Details           |
| ----------------- | ----------------- |
| Total Records     | 12,316            |
| Total Features    | 34                |
| Missing Values    | 0                 |
| Duplicate Records | 0                 |
| Target Variable   | Accident Severity |

**Target Classes**

* Slight Injury
* Serious Injury
* Fatal Injury

The dataset contains information related to accident conditions, driver characteristics, vehicle information, road surface conditions, weather conditions, time of occurrence, and accident severity.

---
# TECHNOLOGIES AND LIBRARIES USED

### Programming Language
* Python

### Data Processing
* Pandas
* NumPy

### Data Visualization
* Matplotlib
* Seaborn
* Plotly

### Machine Learning
* Scikit-learn
* XGBoost (for future experimentation)

### Model Serialization
* Joblib

### Development Environment
* Jupyter Notebook
* Streamlit
* Visual Studio Code

---
# PROJECT WORKFLOW
```
Road Accident Dataset
          │
          ▼
Data Cleaning
          │
          ▼
Data Preprocessing
          │
          ▼
Feature Engineering
          │
          ▼
Exploratory Data Analysis
          │
          ▼
Feature Encoding
          │
          ▼
Train-Test Split
          │
          ▼
Random Forest Classifier
          │
          ▼
Model Evaluation
          │
          ▼
Hotspot Analysis
          │
          ▼
Safety Recommendations
```

---
#  DATA PREPROCESSING
To prepare the dataset for machine learning, several preprocessing techniques were applied:

* Removal of duplicate records
* Handling missing values
* Standardization of categorical values
* Feature engineering for Time of Day
* Label encoding of categorical variables
* Preparation of ML-ready dataset
* Dataset validation and quality checks

---
# EXPLORATORY DATA ANALYSIS (EDA)
A comprehensive Exploratory Data Analysis was performed to understand accident trends and identify important patterns.

The analysis includes:

* Accident Severity Distribution
* Driver Age Analysis
* Weather Condition Analysis
* Road Surface Analysis
* Accident Cause Analysis
* Time of Day Analysis
* Severity vs Weather
* Severity vs Time
* Area-wise Accident Distribution
* Accident Hotspot Heatmaps
* High-Risk Area Identification
* Severity Distribution across Major Accident Causes

The insights obtained from EDA were further used to support feature selection and hotspot identification.

---
# MACHINE LEARNING MODEL
The project employs a **Random Forest Classifier** for accident severity prediction.

### Why Random Forest?
* High prediction accuracy
* Handles categorical variables efficiently
* Less prone to overfitting
* Robust against noisy datasets
* Provides Feature Importance for model interpretation

The trained model predicts accident severity based on multiple contributing factors extracted from the dataset.

---
# MODEL EVALUATION
The trained model was evaluated using multiple performance metrics to ensure reliable prediction quality.

Evaluation Metrics include:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix
* Feature Importance Analysis

These metrics help assess the overall performance and generalization capability of the model.

---
# ACCIDENT HOTSPOT ANALYSIS
Hotspot Analysis was performed to identify accident-prone regions and understand accident patterns across different environmental conditions.

The analysis includes:

* High-Risk Accident Areas
* Area-wise Severity Distribution
* Weather-Time Heatmaps
* Area-Time Heatmaps
* Accident Density Analysis
* Top Accident-Prone Locations

These visualizations help identify locations requiring improved traffic monitoring and safety interventions.

---
# KEY FINDINGS
Some of the major insights obtained from the project include:

* Slight Injury accidents constitute the majority of recorded cases.
* Human-related errors remain the leading cause of road accidents.
* Certain locations consistently experience significantly higher accident frequencies.
* Weather conditions have a noticeable impact on accident severity.
* Evening and Night periods show relatively higher accident occurrence.
* Poor road surface conditions increase accident severity.
* Driver-related factors contribute substantially to accident outcomes.

---
# PROJECT STRUCTURE
```
Road_Accident_Severity_Analyzer/

│── data/
│   ├── raw/
│   └── processed/

│── models/
│   ├── random_forest.pkl
│   ├── feature_encoders.pkl
│   └── target_encoder.pkl

│── outputs/
│   ├── plots/
│   └── reports/

│── config.py
│── preprocessing.py
│── train_model.py
│── evaluate_model.py
│── hotspot_analysis.py
│── requirements.txt
│── README.md
```

---
# HOW TO RUN THE PROJECT
### Step 1

Clone the repository

```bash
git clone <https://github.com/shashwat1801/Capstone_Project.git>
```

### Step 2
Install the required dependencies

```bash
pip install -r requirements.txt
```

### Step 3
Train the Machine Learning model

```bash
python train_model.py
```

### Step 4
Evaluate the trained model

```bash
python evaluate_model.py
```

### Step 5
Generate accident hotspot analysis

```bash
python hotspot_analysis.py
```

---
# GENERATED OUTPUTS
The project automatically generates:

* Classification Report
* Confusion Matrix
* Feature Importance
* Accident Severity Distribution
* Weather Analysis
* Time Analysis
* High-Risk Area Analysis
* Accident Hotspot Heatmaps
* Area-wise Risk Analysis
* Summary Reports

---
# FUTURE ENHANCEMENTS
The project can be further extended by incorporating:

* Interactive Streamlit Dashboard
* GIS-based Accident Mapping
* Real-Time Accident Prediction
* Hyperparameter Optimization
* XGBoost and CatBoost Model Comparison
* Explainable AI (SHAP/LIME)
* Live Traffic Data Integration
* Deep Learning-based Severity Prediction

---
# PROJECT LIMITATIONS
* Historical data only
* No real-time traffic information
* Limited geographical mapping capability
* Model trained using a single Machine Learning algorithm
* External environmental factors were not included

---
# LEARNING OUTCOMES
Through this project, the following concepts were implemented and explored:

* Data Cleaning
* Feature Engineering
* Exploratory Data Analysis
* Machine Learning
* Random Forest Classification
* Model Evaluation
* Data Visualization
* Hotspot Analysis
* Predictive Analytics
* Data-Driven Decision Making

---
# Project by :

**Shashwat**
**Naman Rana**
**Jaspreet Singh**

**IIT Himshikhar 2026**
**Road Accident Severity and Safety Hotspot Analyzer**
