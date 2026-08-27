# California Housing Price Prediction Pipeline

An end-to-end Machine Learning regression workflow that predicts median house values in California districts using Python and Scikit-Learn.

**Overview**
This project builds a production-style machine learning pipeline designed to handle the full lifecycle of a regression model: raw data ingestion, stratified train-test splits, automated data preprocessing, model selection, and serialized inference.

**Key Technical Highlights**
* Stratified Sampling: Implemented StratifiedShuffleSplit based on income categories to preserve representative data distributions and prevent any sampling bias.
* Automated Preprocessing: Designed a modular ColumnTransformer pipeline combining SimpleImputer for missing values, StandardScaler for numeric feature scaling, and OneHotEncoder for categorical features.
* Model Serialization: Utilized joblib to export both the trained pipeline and model artifacts, allowing seamless prediction on new, unseen data without needing to re-train the model.

**Model Evaluation**

| Model | Evaluation Metric (Cross-Validation RMSE) |
| :--- | :--- |
| Linear Regression | ~$69,000 |
| Decision Tree Regressor | ~$69,800 |
| Random Forest Regressor | ~$49,200 (Selected this one!) |

**Project Structure & Usage**
1. Clone the repository to your local machine.
2. Install the necessary dependencies:
   `pip install -r requirements.txt`
3. Execute the script:
   `python main.py`