import os
import unittest
import json
from app import app, DATASET_DIR, MODELS_DIR, STATIC_PLOTS_DIR

class DataClassificationPipelineTestCase(unittest.TestCase):
    
    def setUp(self):
        # Setup Flask test client
        self.app = app.test_client()
        self.app.testing = True
        
        # Ensure we are in a clean state
        self.app.post('/api/reset')
        
    def tearDown(self):
        # Reset state after test
        self.app.post('/api/reset')
        
    def test_full_pipeline(self):
        print("\n--- Starting Integration Test for ML Pipeline ---")
        
        # 1. Generate sample dataset
        print("[Test 1] Generating sample Iris dataset...")
        response = self.app.post('/api/generate-sample', 
                                 data=json.dumps({'type': 'iris'}),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('filename', data)
        self.assertEqual(data['rows'], 150)
        self.assertEqual(data['cols'], 5)
        print("-> Sample generated successfully: ", data['filename'])
        
        # Inspect columns info
        columns = [c['name'] for c in data['columns_info']]
        print("Columns found: ", columns)
        self.assertIn('target', columns)
        
        # 2. Preprocess dataset
        target_col = 'target'
        features = [c for c in columns if c != target_col]
        print(f"[Test 2] Preprocessing features={features}, target={target_col}...")
        
        response = self.app.post('/api/preprocess',
                                 data=json.dumps({
                                     'target_col': target_col,
                                     'features': features,
                                     'impute_strategy': 'mean',
                                     'scale_strategy': 'standard'
                                 }),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('rows_remaining', data)
        self.assertEqual(data['rows_remaining'], 150)
        self.assertEqual(data['features']['numeric'], features)
        print("-> Preprocessing configuration applied successfully.")
        
        # 3. Generate EDA charts
        print("[Test 3] Generating EDA charts...")
        response = self.app.post('/api/eda',
                                 data=json.dumps({
                                     'target_col': target_col,
                                     'features': features
                                 }),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('plots', data)
        self.assertIn('class_distribution', data['plots'])
        self.assertIn('correlation_matrix', data['plots'])
        
        # Verify plot files exist on disk
        class_plot = os.path.join(STATIC_PLOTS_DIR, 'class_distribution.png')
        corr_plot = os.path.join(STATIC_PLOTS_DIR, 'correlation_matrix.png')
        self.assertTrue(os.path.exists(class_plot))
        self.assertTrue(os.path.exists(corr_plot))
        print("-> EDA charts generated and written to disk successfully.")
        
        # 4. Train Model (Decision Tree)
        print("[Test 4] Training Decision Tree model...")
        response = self.app.post('/api/train',
                                 data=json.dumps({
                                     'model_type': 'decision_tree',
                                     'target_col': target_col,
                                     'features': features,
                                     'impute_strategy': 'mean',
                                     'scale_strategy': 'standard',
                                     'test_size': 0.2,
                                     'random_state': 42,
                                     'hyperparams': {
                                         'max_depth': '5',
                                         'min_samples_split': '2'
                                     }
                                 }),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('metrics', data)
        self.assertIn('accuracy', data['metrics'])
        self.assertIn('confusion_matrix_url', data)
        self.assertIn('importance_plot_url', data)
        self.assertIn('classification_report', data)
        
        accuracy = data['metrics']['accuracy']
        self.assertGreaterEqual(accuracy, 0.5) # Iris classification should get high accuracy
        print(f"-> Model trained successfully. Test Accuracy: {accuracy:.4f}")
        
        # Verify pipeline model exists on disk
        pipeline_path = os.path.join(MODELS_DIR, 'active_pipeline.joblib')
        self.assertTrue(os.path.exists(pipeline_path))
        print("-> Serialized active pipeline written to disk successfully.")
        
        # 5. Predict on new sample
        print("[Test 5] Performing inference prediction...")
        # Select typical sample values for Iris (e.g., sepal_length, sepal_width, petal_length, petal_width)
        # Using typical virginica values
        sample_inputs = {
            'sepal_length': 6.0,
            'sepal_width': 3.0,
            'petal_length': 4.8,
            'petal_width': 1.8
        }
        response = self.app.post('/api/predict',
                                 data=json.dumps({'inputs': sample_inputs}),
                                 content_type='application/json')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertIn('prediction', data)
        self.assertIn('confidence', data)
        self.assertIn('probabilities', data)
        
        predicted_label = data['prediction']
        confidence = data['confidence']
        print(f"-> Prediction complete. Output Class: {predicted_label} | Confidence: {confidence:.2f}%")
        self.assertIn(predicted_label, ['setosa', 'versicolor', 'virginica'])
        
        print("--- Integration Test Completed Successfully ---")

if __name__ == '__main__':
    unittest.main()
