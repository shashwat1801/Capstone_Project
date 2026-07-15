# Road Accident Severity and Safety Hotspot Analyzer

## Abstract
This project develops a machine learning solution to predict road accident severity and identify accident hotspots using historical accident records. The goal is to support proactive road safety planning through exploratory data analysis and predictive analytics.

## Problem Statement
Road accidents cause significant social and economic losses. Traditional analysis is reactive and often fails to identify high-risk conditions before accidents occur. This project aims to provide a predictive framework for accident severity classification.

## Objectives
- Perform comprehensive Exploratory Data Analysis (EDA)
- Identify accident-prone locations and conditions
- Predict accident severity using Random Forest
- Interpret important features influencing predictions

## Dataset
- 12,316 accident records
- 34 cleaned features
- Target Variable: Accident Severity
- Engineered Features: Hour, Time_of_Day

## Data Preprocessing
- Removed missing values
- Removed duplicate records
- Standardized categorical values
- Feature engineering for time-based analysis
- Label Encoding for machine learning

## Exploratory Data Analysis
Key analyses performed:
- Accident severity distribution
- Weather condition analysis
- Time-of-day analysis
- Driver age distribution
- Top accident causes
- Hotspot analysis
- Area vs Severity heatmaps
- Area vs Time heatmaps

### Major Findings
- Slight Injury accidents dominate the dataset.
- Office and Residential areas experience the highest accident frequency.
- Afternoon and Evening are the most accident-prone periods.
- Improper distancing and careless driving are the leading causes.

## Machine Learning Model
Algorithm: Random Forest Classifier

Workflow:
1. Data preprocessing
2. Feature encoding
3. Train-test split (80:20)
4. Model training
5. Evaluation using confusion matrix and classification metrics

## Important Features
- Number of Casualties
- Hour
- Cause of Accident
- Day of Week
- Vehicle Type
- Driver Age
- Driving Experience

## Results
The Random Forest model achieved reliable performance for predicting Slight Injury cases while highlighting the challenge of class imbalance for Serious and Fatal injuries. Feature importance analysis improved interpretability of predictions.

## Recommendations
- Improve road infrastructure in hotspot locations.
- Strengthen enforcement against unsafe driving behaviour.
- Increase monitoring during afternoon and evening traffic.
- Use predictive analytics for proactive accident prevention.

## Future Scope
- GIS-based accident mapping
- Real-time prediction dashboard using Streamlit
- Integration with live traffic and weather APIs
- Compare Random Forest with XGBoost and LightGBM

## Conclusion
This project demonstrates that combining exploratory data analysis with machine learning provides meaningful insights into accident severity and hotspot identification. The developed framework can assist authorities in making evidence-based road safety decisions.

## References
- Kaggle Road Accident Dataset
- Scikit-learn Documentation
- Pandas Documentation
- Matplotlib & Seaborn Documentation
