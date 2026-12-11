# 💳 Digital Payment Fraud Detection System

## 📌 Project Overview

The **Digital Payment Fraud Detection System** is a Machine Learning-based application designed to identify suspicious mobile-money transactions and assess their fraud risk.

The system uses multiple machine learning algorithms to analyze transaction patterns, estimate fraud probabilities, and provide risk indicators through an interactive Streamlit dashboard.

This project is developed using Python and the PaySim synthetic mobile-money transaction dataset.

## 🚀 Features

- Digital payment fraud risk detection
- Multiple Machine Learning model comparison
- Transaction risk scoring and classification
- Interactive Streamlit dashboard
- SHAP-based model explainability
- Fraud monitoring and anomaly analysis
- Batch transaction detection using CSV uploads
- Model performance evaluation
- Data visualization and reporting

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- LightGBM
- Imbalanced-learn
- SHAP
- Plotly
- Streamlit
- Joblib

## 🤖 Machine Learning Models

The following algorithms are implemented and evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost
4. XGBoost with SMOTE
5. LightGBM
6. Isolation Forest

## 📊 Dataset

**PaySim Mobile Money Dataset**

The dataset contains simulated mobile-money transactions and is used to train and evaluate the fraud detection models.

Dataset source:
https://www.kaggle.com/datasets/ealaxi/paysim1

Note: The dataset is synthetic and does not contain real banking transaction records.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/nhimpineuate/Digital-payment-fraud-detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Digital-payment-fraud-detection
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux / macOS:

```bash
source venv/bin/activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

The application will open in your browser.

## 📈 Model Evaluation

The models are evaluated using the following metrics:

- Precision
- Recall
- F1-Score
- PR-AUC
- ROC-AUC
- Confusion Matrix

PR-AUC is used as the primary evaluation metric due to the highly imbalanced nature of the dataset.

## 🔍 Explainability

The system uses SHAP (SHapley Additive exPlanations) to identify the features contributing to suspicious transaction predictions.

This improves model interpretability and supports transaction investigation.

## 🌐 Live Application

Try the application here:

https://digital-payment-fraud-detection.streamlit.app/

## 📁 Project Structure

```text
Digital-payment-fraud-detection/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── raw/
│   └── processed/
│
├── images/
│
├── models/
│   └── best_model.joblib
│
├── reports/
│
└── src/
    ├── config.py
    ├── data_processing.py
    ├── feature_engineering.py
    ├── models.py
    ├── train.py
    ├── evaluate.py
    ├── explain.py
    ├── predict.py
    └── make_demo_data.py
```

## ⚠️ Limitations

- The dataset is synthetic and may not fully represent real-world fraud patterns.
- Model performance may differ when applied to real financial transactions.
- Continuous monitoring and retraining are necessary for practical deployment.

## 🔮 Future Enhancements

- Real-time fraud detection API
- Advanced transaction velocity features
- Cost-sensitive threshold optimization
- Fraud pattern drift monitoring
- Integration with secure payment systems
- Enhanced dashboard analytics

## 👨‍💻 Author

**Gavara Krishna Vamsi**

GitHub: https://github.com/nhimpineuate

## 📜 License

This project is licensed under the MIT License.

---

⭐ If you find this project useful, consider giving it a star!
