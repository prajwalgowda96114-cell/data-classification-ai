import os
import json
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for server
import matplotlib.pyplot as plt
import seaborn as sns
from flask import Flask, render_template, request, jsonify, send_from_directory
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, OneHotEncoder, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

app = Flask(__name__)
app.secret_key = 'data-classification-ai-secret'

# Configure directories
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
MODELS_DIR = os.path.join(BASE_DIR, 'models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
STATIC_PLOTS_DIR = os.path.join(BASE_DIR, 'static', 'plots')

for d in [DATASET_DIR, MODELS_DIR, REPORTS_DIR, STATIC_PLOTS_DIR]:
    os.makedirs(d, exist_ok=True)

# Global in-memory state (resets on restart)
# In production, this would use a database or session store, but for local usage a global state is clean and simple.
CURRENT_DATASET_PATH = None
MODEL_HISTORY = {}  # Store model evaluations for comparison

def clean_old_plots():
    """Remove previous plot images from static directory."""
    for f in os.listdir(STATIC_PLOTS_DIR):
        if f.endswith('.png'):
            try:
                os.remove(os.path.join(STATIC_PLOTS_DIR, f))
            except Exception:
                pass

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    global CURRENT_DATASET_PATH
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if not file.filename.endswith('.csv'):
        return jsonify({'error': 'Only CSV files are supported'}), 400
    
    try:
        path = os.path.join(DATASET_DIR, 'uploaded_dataset.csv')
        file.save(path)
        CURRENT_DATASET_PATH = path
        
        # Load and analyze
        df = pd.read_csv(path)
        return get_dataset_stats(df, "uploaded_dataset.csv")
    except Exception as e:
        return jsonify({'error': f'Failed to process file: {str(e)}'}), 500

@app.route('/api/generate-sample', methods=['POST'])
def generate_sample():
    global CURRENT_DATASET_PATH
    dataset_type = request.json.get('type', 'churn')
    
    try:
        path = os.path.join(DATASET_DIR, 'sample_dataset.csv')
        
        if dataset_type == 'iris':
            from sklearn.datasets import load_iris
            iris = load_iris(as_frame=True)
            df = iris.frame
            df.columns = [c.replace(' (cm)', '').replace(' ', '_') for c in df.columns]
            # Map target numbers to text labels
            target_names = iris.target_names
            df['target'] = df['target'].map(lambda x: target_names[x])
            
        elif dataset_type == 'wine':
            from sklearn.datasets import load_wine
            wine = load_wine(as_frame=True)
            df = wine.frame
            df.columns = [c.replace(' ', '_') for c in df.columns]
            target_names = wine.target_names
            df['target'] = df['target'].map(lambda x: target_names[x])
            
        else:  # Default: Churn (Customer Churn synthetic dataset)
            np.random.seed(42)
            n_samples = 400
            
            age = np.random.randint(18, 70, size=n_samples)
            tenure = np.random.randint(1, 72, size=n_samples)
            monthly_charges = np.random.uniform(20.0, 120.0, size=n_samples)
            support_calls = np.random.randint(0, 10, size=n_samples)
            contract_type = np.random.choice(['Month-to-month', 'One year', 'Two year'], size=n_samples)
            payment_method = np.random.choice(['Electronic check', 'Mailed check', 'Bank transfer', 'Credit card'], size=n_samples)
            
            # Simple rules for churn logic with some noise
            churn_prob = 0.1 + (support_calls * 0.08) - (tenure * 0.005) + (monthly_charges * 0.002)
            churn_prob = np.clip(churn_prob, 0.01, 0.99)
            churn = np.random.binomial(1, churn_prob)
            churn_labels = np.where(churn == 1, 'Yes', 'No')
            
            # Introduce some missing values to test missing value imputation
            support_calls = support_calls.astype(float)
            missing_indices = np.random.choice(n_samples, size=15, replace=False)
            support_calls[missing_indices] = np.nan
            
            df = pd.DataFrame({
                'Age': age,
                'Tenure_Months': tenure,
                'Monthly_Charges': monthly_charges,
                'Support_Calls': support_calls,
                'Contract': contract_type,
                'Payment_Method': payment_method,
                'Churn': churn_labels
            })
            
        df.to_csv(path, index=False)
        CURRENT_DATASET_PATH = path
        return get_dataset_stats(df, f"sample_{dataset_type}.csv")
        
    except Exception as e:
        return jsonify({'error': f'Failed to generate sample: {str(e)}'}), 500

def get_dataset_stats(df, filename):
    # Get basic columns, nulls, types
    stats = []
    for col in df.columns:
        null_count = int(df[col].isnull().sum())
        unique_count = int(df[col].nunique())
        dtype = str(df[col].dtype)
        
        # Get dynamic options or ranges
        sample_vals = df[col].dropna().unique()[:5].tolist()
        sample_str = ", ".join([str(v) for v in sample_vals])
        if unique_count > 5:
            sample_str += "..."
            
        stats.append({
            'name': col,
            'type': dtype,
            'missing': null_count,
            'unique': unique_count,
            'sample': sample_str
        })
        
    # Preview (first 10 rows)
    preview_data = df.head(10).replace({np.nan: None}).to_dict(orient='records')
    
    return jsonify({
        'filename': filename,
        'rows': int(df.shape[0]),
        'cols': int(df.shape[1]),
        'columns_info': stats,
        'preview': preview_data
    })

@app.route('/api/preprocess', methods=['POST'])
def preprocess_options():
    global CURRENT_DATASET_PATH
    if not CURRENT_DATASET_PATH or not os.path.exists(CURRENT_DATASET_PATH):
        return jsonify({'error': 'No dataset loaded. Please upload a dataset first.'}), 400
    
    try:
        data = request.json
        target_col = data.get('target_col')
        selected_features = data.get('features', [])
        impute_strategy = data.get('impute_strategy', 'mean')  # mean, median, mode, drop
        scale_strategy = data.get('scale_strategy', 'standard')  # standard, minmax, robust, none
        
        if not target_col:
            return jsonify({'error': 'Target column must be specified.'}), 400
        if not selected_features:
            return jsonify({'error': 'At least one feature must be selected.'}), 400
        
        # Load data
        df = pd.read_csv(CURRENT_DATASET_PATH)
        
        if target_col not in df.columns:
            return jsonify({'error': f'Target column "{target_col}" not found in dataset.'}), 400
            
        # Filter columns
        all_cols = selected_features + [target_col]
        for col in all_cols:
            if col not in df.columns:
                return jsonify({'error': f'Column "{col}" not found in dataset.'}), 400
                
        df_sub = df[all_cols].copy()
        
        # Separate features and target
        X = df_sub[selected_features].copy()
        y = df_sub[target_col].copy()
        
        # 1. Handle Missing Values in features
        num_features = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Drop rows with missing target values first
        valid_target_idx = y.notnull()
        X = X[valid_target_idx]
        y = y[valid_target_idx]
        
        if impute_strategy == 'drop':
            # Drop rows with any missing feature values
            valid_rows = X.notnull().all(axis=1)
            X = X[valid_rows]
            y = y[valid_rows]
        else:
            # Impute numeric
            if num_features:
                if impute_strategy == 'mode':
                    num_imputer = SimpleImputer(strategy='most_frequent')
                elif impute_strategy == 'median':
                    num_imputer = SimpleImputer(strategy='median')
                else: # mean
                    num_imputer = SimpleImputer(strategy='mean')
                X[num_features] = num_imputer.fit_transform(X[num_features])
            
            # Impute categorical (always use mode/most_frequent for categories)
            if cat_features:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                X[cat_features] = cat_imputer.fit_transform(X[cat_features])
                
        # 2. Check remaining missing targets
        if y.isnull().any():
            y = y.fillna(y.mode()[0])
            
        # Get target details
        y_unique = y.unique().tolist()
        
        # Prepare summaries of variables for client
        return jsonify({
            'message': 'Preprocessing settings configured successfully.',
            'rows_remaining': len(X),
            'target': {
                'name': target_col,
                'classes': [str(c) for c in y_unique],
                'class_counts': y.value_counts().to_dict()
            },
            'features': {
                'numeric': num_features,
                'categorical': cat_features
            }
        })
        
    except Exception as e:
        return jsonify({'error': f'Error preprocessing: {str(e)}'}), 500

@app.route('/api/eda', methods=['POST'])
def generate_eda_charts():
    global CURRENT_DATASET_PATH
    if not CURRENT_DATASET_PATH or not os.path.exists(CURRENT_DATASET_PATH):
        return jsonify({'error': 'No dataset loaded.'}), 400
        
    try:
        data = request.json
        target_col = data.get('target_col')
        selected_features = data.get('features', [])
        
        if not target_col:
            return jsonify({'error': 'Target column must be selected first.'}), 400
            
        df = pd.read_csv(CURRENT_DATASET_PATH)
        
        clean_old_plots()
        
        # Save plot names and locations
        plots = {}
        
        # 1. Target Class Distribution
        plt.figure(figsize=(6, 4))
        sns.set_theme(style="darkgrid")
        # Apply dark mode style fits
        plt.rcParams.update({
            'grid.color': '#1e293b',
            'axes.facecolor': '#0f172a',
            'figure.facecolor': '#0f172a',
            'text.color': '#f8fafc',
            'axes.labelcolor': '#cbd5e1',
            'xtick.color': '#94a3b8',
            'ytick.color': '#94a3b8',
            'axes.edgecolor': '#334155'
        })
        
        # Class distribution plot
        sns.countplot(x=target_col, data=df, hue=target_col, legend=False, palette="viridis")
        plt.title('Target Class Distribution', fontsize=14, color='#f8fafc', pad=15)
        plt.xlabel(target_col, fontsize=12, color='#cbd5e1')
        plt.ylabel('Count', fontsize=12, color='#cbd5e1')
        plt.tight_layout()
        
        class_dist_path = os.path.join(STATIC_PLOTS_DIR, 'class_distribution.png')
        plt.savefig(class_dist_path, facecolor='#0f172a', edgecolor='none')
        plt.close()
        plots['class_distribution'] = '/static/plots/class_distribution.png'
        
        # 2. Correlation Matrix for Numeric columns
        numeric_cols = df[selected_features].select_dtypes(include=[np.number]).columns.tolist()
        if len(numeric_cols) > 1:
            plt.figure(figsize=(8, 6))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", 
                        linewidths=0.5, cbar=True, annot_kws={"size": 10})
            plt.title('Correlation Matrix', fontsize=14, color='#f8fafc', pad=15)
            plt.tight_layout()
            
            corr_path = os.path.join(STATIC_PLOTS_DIR, 'correlation_matrix.png')
            plt.savefig(corr_path, facecolor='#0f172a', edgecolor='none')
            plt.close()
            plots['correlation_matrix'] = '/static/plots/correlation_matrix.png'
        
        # 3. Distribution of top numeric feature relative to target
        if numeric_cols:
            # Find the numeric feature with highest variance or correlation if available, or just pick the first one
            dist_col = numeric_cols[0]
            plt.figure(figsize=(7, 4.5))
            
            # Determine if target is categorical and plot KDE or Boxplot
            if df[target_col].nunique() <= 10:
                sns.boxplot(x=target_col, y=dist_col, data=df, palette="plasma", hue=target_col, legend=False)
                plt.title(f'Distribution of {dist_col} by {target_col}', fontsize=14, color='#f8fafc', pad=15)
            else:
                sns.histplot(data=df, x=dist_col, kde=True, color='#8b5cf6')
                plt.title(f'Distribution of {dist_col}', fontsize=14, color='#f8fafc', pad=15)
                
            plt.xlabel(target_col, fontsize=12, color='#cbd5e1')
            plt.ylabel(dist_col, fontsize=12, color='#cbd5e1')
            plt.tight_layout()
            
            dist_path = os.path.join(STATIC_PLOTS_DIR, 'feature_distribution.png')
            plt.savefig(dist_path, facecolor='#0f172a', edgecolor='none')
            plt.close()
            plots['feature_distribution'] = '/static/plots/feature_distribution.png'
            
        return jsonify({
            'message': 'EDA charts generated successfully.',
            'plots': plots
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to generate EDA: {str(e)}'}), 500

@app.route('/api/train', methods=['POST'])
def train_model():
    global CURRENT_DATASET_PATH, MODEL_HISTORY
    if not CURRENT_DATASET_PATH or not os.path.exists(CURRENT_DATASET_PATH):
        return jsonify({'error': 'No dataset loaded.'}), 400
        
    try:
        data = request.json
        model_type = data.get('model_type')  # logistic_regression, decision_tree, knn, naive_bayes
        target_col = data.get('target_col')
        selected_features = data.get('features', [])
        impute_strategy = data.get('impute_strategy', 'mean')
        scale_strategy = data.get('scale_strategy', 'standard')
        test_size = float(data.get('test_size', 0.2))
        random_state = int(data.get('random_state', 42))
        hyperparams = data.get('hyperparams', {})
        
        # Load dataset
        df = pd.read_csv(CURRENT_DATASET_PATH)
        
        # Preprocessing setup
        all_cols = selected_features + [target_col]
        df_sub = df[all_cols].dropna(subset=[target_col]).copy()
        
        X = df_sub[selected_features].copy()
        y = df_sub[target_col].copy()
        
        # Imputers, Scale, Encoder setup
        num_features = X.select_dtypes(include=[np.number]).columns.tolist()
        cat_features = X.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # 1. Imputation
        num_imputer = None
        cat_imputer = None
        
        if num_features:
            if impute_strategy == 'drop':
                pass # Already handled by subset drops if any, but let's be safe
            else:
                strategy = 'median' if impute_strategy == 'median' else ('most_frequent' if impute_strategy == 'mode' else 'mean')
                num_imputer = SimpleImputer(strategy=strategy)
                X[num_features] = num_imputer.fit_transform(X[num_features])
                
        if cat_features:
            cat_imputer = SimpleImputer(strategy='most_frequent')
            X[cat_features] = cat_imputer.fit_transform(X[cat_features])
            
        # Handing row drops if strategy is 'drop'
        if impute_strategy == 'drop':
            valid_rows = X.notnull().all(axis=1)
            X = X[valid_rows]
            y = y[valid_rows]
            
        # 2. Scaling
        scaler = None
        if num_features and scale_strategy != 'none':
            if scale_strategy == 'minmax':
                scaler = MinMaxScaler()
            elif scale_strategy == 'robust':
                scaler = RobustScaler()
            else:
                scaler = StandardScaler()
            X[num_features] = scaler.fit_transform(X[num_features])
            
        # 3. Categorical encoding
        encoder = None
        encoded_cols = []
        X_encoded = X[num_features].copy() # Start with numeric
        
        if cat_features:
            encoder = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
            cat_encoded = encoder.fit_transform(X[cat_features])
            
            # Create feature names for one-hot cols
            encoded_names = encoder.get_feature_names_out(cat_features)
            encoded_df = pd.DataFrame(cat_encoded, columns=encoded_names, index=X.index)
            X_encoded = pd.concat([X_encoded, encoded_df], axis=1)
            encoded_cols = encoded_names.tolist()
            
        # Encode Target (y)
        label_encoder = LabelEncoder()
        y_encoded = label_encoder.fit_transform(y)
        classes_mapping = label_encoder.classes_.tolist()
        
        # Train/Test Split
        X_train, X_test, y_train, y_test = train_test_split(
            X_encoded, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
        )
        
        # Model selection and Hyperparameter setup
        if model_type == 'logistic_regression':
            c_val = float(hyperparams.get('C', 1.0))
            penalty = hyperparams.get('penalty', 'l2')
            model = LogisticRegression(C=c_val, penalty=penalty, max_iter=2000, random_state=random_state)
            model_name = "Logistic Regression"
            
        elif model_type == 'decision_tree':
            max_depth = hyperparams.get('max_depth', '')
            max_depth = int(max_depth) if max_depth and max_depth != 'None' else None
            min_samples_split = int(hyperparams.get('min_samples_split', 2))
            model = DecisionTreeClassifier(max_depth=max_depth, min_samples_split=min_samples_split, random_state=random_state)
            model_name = "Decision Tree"
            
        elif model_type == 'knn':
            n_neighbors = int(hyperparams.get('n_neighbors', 5))
            weights = hyperparams.get('weights', 'uniform')
            model = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights)
            model_name = "K-Nearest Neighbors"
            
        elif model_type == 'naive_bayes':
            model = GaussianNB()
            model_name = "Naive Bayes"
            
        else:
            return jsonify({'error': f'Unsupported model type: {model_type}'}), 400
            
        # Train model
        model.fit(X_train, y_train)
        
        # Predict & Evaluate
        y_pred = model.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
        
        # Generate Confusion Matrix Heatmap
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 4.5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=classes_mapping, yticklabels=classes_mapping)
        plt.title(f'Confusion Matrix: {model_name}', color='#f8fafc', pad=15)
        plt.ylabel('Actual Class', color='#cbd5e1')
        plt.xlabel('Predicted Class', color='#cbd5e1')
        plt.tight_layout()
        
        cm_filename = f'confusion_matrix_{model_type}.png'
        cm_path = os.path.join(STATIC_PLOTS_DIR, cm_filename)
        plt.savefig(cm_path, facecolor='#0f172a')
        plt.close()
        
        # Feature Importance / Coefficients (if applicable)
        feat_importances = []
        importance_plot_url = None
        
        feature_names = num_features + encoded_cols
        
        if model_type == 'decision_tree':
            importances = model.feature_importances_
            feat_importances = sorted(
                zip(feature_names, [float(i) for i in importances]),
                key=lambda x: x[1], reverse=True
            )
        elif model_type == 'logistic_regression':
            # For multiclass, coefficients are shape (n_classes, n_features)
            # We take mean absolute coefficient across classes as an index of importance
            coefs = np.mean(np.abs(model.coef_), axis=0) if len(model.coef_.shape) > 1 else np.abs(model.coef_[0])
            feat_importances = sorted(
                zip(feature_names, [float(c) for c in coefs]),
                key=lambda x: x[1], reverse=True
            )
            
        if feat_importances:
            # Plot top 10 features
            top_feats = feat_importances[:10]
            names, vals = zip(*top_feats)
            
            plt.figure(figsize=(7, 4.5))
            y_pos = np.arange(len(names))
            plt.barh(y_pos, vals, align='center', color='#8b5cf6')
            plt.yticks(y_pos, names, fontsize=10)
            plt.gca().invert_yaxis()  # top-down
            plt.xlabel('Importance Score / Coefficient' if model_type == 'logistic_regression' else 'Feature Importance', color='#cbd5e1')
            plt.title(f'Feature Importance: {model_name}', color='#f8fafc', pad=15)
            plt.tight_layout()
            
            feat_filename = f'feature_importance_{model_type}.png'
            feat_path = os.path.join(STATIC_PLOTS_DIR, feat_filename)
            plt.savefig(feat_path, facecolor='#0f172a')
            plt.close()
            importance_plot_url = f'/static/plots/{feat_filename}'
            
        # Save classification report as string
        report = classification_report(y_test, y_pred, target_names=classes_mapping, zero_division=0)
        report_path = os.path.join(REPORTS_DIR, f'report_{model_type}.txt')
        with open(report_path, 'w') as f:
            f.write(report)
            
        # Compile preprocessing & model pipeline into a single file
        pipeline = {
            'model': model,
            'model_type': model_type,
            'model_name': model_name,
            'features': selected_features,
            'num_features': num_features,
            'cat_features': cat_features,
            'num_imputer': num_imputer,
            'cat_imputer': cat_imputer,
            'impute_strategy': impute_strategy,
            'scaler': scaler,
            'scale_strategy': scale_strategy,
            'encoder': encoder,
            'label_encoder': label_encoder,
            'classes_mapping': classes_mapping,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1)
        }
        
        # Save pipeline file
        pipeline_path = os.path.join(MODELS_DIR, 'active_pipeline.joblib')
        joblib.dump(pipeline, pipeline_path)
        
        # Save history for comparison charts
        MODEL_HISTORY[model_type] = {
            'name': model_name,
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1)
        }
        
        # Create details for dynamic predictive form inputs
        # (needs limits/choices from original data)
        feature_meta = {}
        for feature in selected_features:
            if feature in num_features:
                feature_meta[feature] = {
                    'type': 'numeric',
                    'min': float(df[feature].min()),
                    'max': float(df[feature].max()),
                    'default': float(df[feature].mean() if df[feature].notnull().any() else 0.0)
                }
            else:
                options = df[feature].dropna().unique().tolist()
                feature_meta[feature] = {
                    'type': 'categorical',
                    'options': [str(o) for o in options],
                    'default': str(options[0]) if options else ''
                }
                
        # Return evaluation summary
        return jsonify({
            'message': f'Model {model_name} trained successfully!',
            'model_type': model_type,
            'model_name': model_name,
            'metrics': {
                'accuracy': float(accuracy),
                'precision': float(precision),
                'recall': float(recall),
                'f1': float(f1)
            },
            'confusion_matrix_url': f'/static/plots/{cm_filename}',
            'importance_plot_url': importance_plot_url,
            'classification_report': report,
            'feature_meta': feature_meta,
            'history': MODEL_HISTORY
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Training failed: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
def make_prediction():
    try:
        pipeline_path = os.path.join(MODELS_DIR, 'active_pipeline.joblib')
        if not os.path.exists(pipeline_path):
            return jsonify({'error': 'No trained model pipeline found. Please train a model first.'}), 400
            
        pipeline = joblib.load(pipeline_path)
        
        model = pipeline['model']
        selected_features = pipeline['features']
        num_features = pipeline['num_features']
        cat_features = pipeline['cat_features']
        num_imputer = pipeline['num_imputer']
        cat_imputer = pipeline['cat_imputer']
        scaler = pipeline['scaler']
        encoder = pipeline['encoder']
        label_encoder = pipeline['label_encoder']
        classes_mapping = pipeline['classes_mapping']
        
        # Get raw data from input
        raw_inputs = request.json.get('inputs', {})
        
        # Construct dataframe row
        df_row = pd.DataFrame([raw_inputs])
        
        # Ensure all features exist in row, fill missing with None
        for col in selected_features:
            if col not in df_row.columns:
                df_row[col] = None
                
        X_pred = df_row[selected_features].copy()
        
        # 1. Apply Imputers
        if num_features and num_imputer:
            X_pred[num_features] = num_imputer.transform(X_pred[num_features])
        if cat_features and cat_imputer:
            X_pred[cat_features] = cat_imputer.transform(X_pred[cat_features])
            
        # 2. Apply Scaler
        if num_features and scaler:
            X_pred[num_features] = scaler.transform(X_pred[num_features])
            
        # 3. Apply Encoder
        X_encoded = X_pred[num_features].copy()
        if cat_features and encoder:
            cat_encoded = encoder.transform(X_pred[cat_features])
            encoded_names = encoder.get_feature_names_out(cat_features)
            encoded_df = pd.DataFrame(cat_encoded, columns=encoded_names, index=X_pred.index)
            X_encoded = pd.concat([X_encoded, encoded_df], axis=1)
            
        # Make Prediction
        pred_encoded = model.predict(X_encoded)[0]
        pred_label = label_encoder.inverse_transform([pred_encoded])[0]
        
        # Confidence probabilities
        confidence = 100.0
        probabilities = {}
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X_encoded)[0]
            confidence = float(probs[pred_encoded] * 100)
            
            for idx, prob in enumerate(probs):
                class_label = str(classes_mapping[idx])
                probabilities[class_label] = float(prob * 100)
                
        return jsonify({
            'prediction': str(pred_label),
            'confidence': round(confidence, 2),
            'probabilities': probabilities
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/api/history', methods=['GET'])
def get_model_history():
    return jsonify(MODEL_HISTORY)

@app.route('/api/reset', methods=['POST'])
def reset_app():
    global CURRENT_DATASET_PATH, MODEL_HISTORY
    CURRENT_DATASET_PATH = None
    MODEL_HISTORY = {}
    clean_old_plots()
    active_pipe = os.path.join(MODELS_DIR, 'active_pipeline.joblib')
    if os.path.exists(active_pipe):
        try:
            os.remove(active_pipe)
        except Exception:
            pass
    return jsonify({'message': 'Application state reset successfully.'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
