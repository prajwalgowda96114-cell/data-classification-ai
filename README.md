# Data Classification Using AI

A comprehensive supervised machine learning dashboard application designed to enable users to upload tabular CSV datasets, perform dynamic preprocessing operations, execute Exploratory Data Analysis (EDA) visualizations, train and tune machine learning classification models, inspect detailed model performance, and test custom predictions through an interactive user interface.

## Core Features
1. **Dataset Upload & Preview**: Custom CSV uploading + instant sample generators (Iris, Wine, Synthetic Customer Churn). Includes full column statistics and a scrollable table preview.
2. **Interactive Data Preprocessing**: Custom select features and target columns, configure numerical imputation (mean, median, mode, drop), and choose feature scaling algorithms (Standard, MinMaxScaler, RobustScaler). Dynamically handles category-to-integer target maps and categorical features One-Hot encoding.
3. **Exploratory Data Analysis (EDA)**: Generate class distributions, numerical distributions, and multi-variable correlation heatmaps via Seaborn and Matplotlib.
4. **Configurable Model Training**: Supports Logistic Regression, Decision Trees, K-Nearest Neighbors (KNN), and Gaussian Naive Bayes with adjustable parameters and validation split controls. Includes an execution logging terminal console.
5. **Model Evaluation & Tuning**: Outputs evaluation scores (Accuracy, Precision, Recall, F1-Score), renders Confusion Matrix heatmaps, plots feature importance ranks, displays text classification reports, and maintains model history comparison charts (via Chart.js).
6. **Inference/Prediction Module**: Generates a dynamic test form matching the shape of selected training features (showing valid input range boundaries for numeric fields and dropdown selectors for categoricals) to perform prediction and return confidence probability bars.

## Tech Stack
- **Backend**: Python 3.11+, Flask
- **Data & Machine Learning**: Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib
- **Frontend**: HTML5, Vanilla CSS3 (custom glassmorphism styling, variables, flexbox/grid layout), Vanilla JS (Fetch API/AJAX, Chart.js)

## Setup & Running Guide

### 1. Prerequisites
Make sure you have Python 3.11+ installed. Check your version with:
```bash
python --version
```

### 2. Install Dependencies
Navigate into the project directory and install the necessary requirements:
```bash
cd data-classification-ai
pip install -r requirements.txt
```

### 3. Run the Server
Launch the Flask development server:
```bash
python app.py
```
This runs the application locally at `http://127.0.0.1:5000/`.

### 4. Project Structure
```
data-classification-ai/
├── app.py                  # Flask main backend router & ML pipelines
├── requirements.txt        # Python library dependencies
├── README.md               # User documentation
├── dataset/                # Storage directory for CSV files
├── models/                 # Stored pipelines & trained serialized models
├── reports/                # Logged evaluation text reports
├── static/
│   ├── css/
│   │   └── style.css       # Premium glassmorphism dark-theme layout stylesheet
│   ├── js/
│   │   └── main.js        # Tab navigations, dynamic inputs, and API handlers
│   └── plots/              # Dynamic charts and heatmap outputs (temp plots)
└── templates/
    └── index.html          # Dashboard templates structure
```
