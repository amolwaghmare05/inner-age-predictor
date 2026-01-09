"""
Inner Age Prediction Flask Backend - Python 3.14 Compatible Version
This is a compatibility wrapper to avoid import issues with Python 3.14
"""

import sys
import os

# Disable threading in problematic libraries before import
os.environ['JOBLIB_MULTIPROCESSING'] = '0'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

# Import in specific order to avoid issues
try:
    import pickle
    print("Loading numpy...")
    import numpy as np
    print("Loading flask...")
    from flask import Flask, request, jsonify, render_template, send_file, make_response
    print("Loading flask_cors...")
    from flask_cors import CORS
    from datetime import datetime
    from io import BytesIO
    import tempfile
    print("Loading pandas...")
    import pandas as pd
    
    # Try reportlab imports
    try:
        from reportlab.lib.pagesizes import letter, A4
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import inch
        from reportlab.lib import colors
        from reportlab.graphics.shapes import Drawing
        from reportlab.graphics.charts.piecharts import Pie
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        REPORTLAB_AVAILABLE = True
    except Exception as e:
        print(f"Warning: ReportLab not fully available: {e}")
        REPORTLAB_AVAILABLE = False
    
    print("✅ Basic imports successful!")
    
except Exception as e:
    print(f"❌ Critical import error: {e}")
    sys.exit(1)

app = Flask(__name__)
CORS(app)

# Global variables
model = None
encoders = None

def load_model_and_encoders():
    """Load model using pickle as fallback"""
    global model, encoders
    
    try:
        model_path = os.path.join('model', 'inner_age_model.pkl')
        encoders_path = os.path.join('model', 'encoders.pkl')
        
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}")
            return None, None
        
        if not os.path.exists(encoders_path):
            print(f"Encoders file not found: {encoders_path}")
            return None, None
        
        # Load using pickle directly to avoid joblib issues
        with open(model_path, 'rb') as f:
            model = pickle.load(f)
        
        with open(encoders_path, 'rb') as f:
            encoders = pickle.load(f)
        
        print("✅ Model and encoders loaded successfully!")
        return model, encoders
        
    except Exception as e:
        print(f"❌ Error loading model: {str(e)}")
        import traceback
        traceback.print_exc()
        return None, None

def validate_input_data(data):
    """Validate input data"""
    errors = []
    
    required_fields = {
        'actual_age': {'type': (int, float), 'min': 1, 'max': 120},
        'sleep_hours': {'type': (int, float), 'min': 1, 'max': 24},
        'exercise_frequency': {'type': str, 'options': ['daily', 'weekly', 'rarely']},
        'diet_quality': {'type': int, 'min': 1, 'max': 5},
        'smoking': {'type': str, 'options': ['yes', 'no']},
        'alcohol': {'type': str, 'options': ['never', 'occasionally', 'regularly']},
        'stress_level': {'type': int, 'min': 1, 'max': 5},
        'bmi': {'type': (int, float), 'min': 10, 'max': 50},
        'screen_time': {'type': (int, float), 'min': 0, 'max': 24},
        'water_intake': {'type': (int, float), 'min': 0, 'max': 10},
        'mental_health': {'type': int, 'min': 1, 'max': 5}
    }
    
    for field in required_fields:
        if field not in data:
            errors.append(f"Missing required field: {field}")
            continue
        
        value = data[field]
        rules = required_fields[field]
        
        if not isinstance(value, rules['type']):
            if rules['type'] == (int, float):
                try:
                    data[field] = float(value)
                except (ValueError, TypeError):
                    errors.append(f"Field '{field}' must be a number")
                    continue
            elif rules['type'] == int:
                try:
                    data[field] = int(value)
                except (ValueError, TypeError):
                    errors.append(f"Field '{field}' must be an integer")
                    continue
        
        if 'min' in rules and data[field] < rules['min']:
            errors.append(f"Field '{field}' must be >= {rules['min']}")
        
        if 'max' in rules and data[field] > rules['max']:
            errors.append(f"Field '{field}' must be <= {rules['max']}")
        
        if 'options' in rules and data[field] not in rules['options']:
            errors.append(f"Field '{field}' must be one of: {rules['options']}")
    
    if 'existing_diseases' not in data:
        data['existing_diseases'] = ''
    
    return errors

def prepare_input_features(data, encoders):
    """Prepare features for prediction"""
    try:
        # Categorical features to encode
        categorical_features = ['exercise_frequency', 'smoking', 'alcohol']
        
        # Create feature dict
        features = {
            'actual_age': data['actual_age'],
            'sleep_hours': data['sleep_hours'],
            'diet_quality': data['diet_quality'],
            'stress_level': data['stress_level'],
            'bmi': data['bmi'],
            'screen_time': data['screen_time'],
            'water_intake': data['water_intake'],
            'mental_health': data['mental_health']
        }
        
        # Encode categorical features
        for feature in categorical_features:
            encoder = encoders[feature]
            encoded_value = encoder.transform([data[feature]])[0]
            features[feature] = encoded_value
        
        # Convert to DataFrame
        input_df = pd.DataFrame([features])
        
        return input_df
        
    except Exception as e:
        print(f"Error preparing features: {str(e)}")
        return None

@app.route('/')
def home():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    status = {
        'status': 'healthy',
        'model_loaded': model is not None,
        'encoders_loaded': encoders is not None,
        'timestamp': datetime.now().isoformat()
    }
    return jsonify(status)

@app.route('/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    global model, encoders
    
    try:
        # Get JSON data
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Validate input
        errors = validate_input_data(data)
        if errors:
            return jsonify({'error': 'Validation failed', 'details': errors}), 400
        
        # Check if model is loaded
        if model is None or encoders is None:
            return jsonify({'error': 'Model not loaded. Please restart the server.'}), 500
        
        # Prepare features
        input_features = prepare_input_features(data, encoders)
        
        if input_features is None:
            return jsonify({'error': 'Failed to prepare input features'}), 500
        
        # Make prediction
        predicted_age = model.predict(input_features)[0]
        actual_age = data['actual_age']
        age_difference = predicted_age - actual_age
        
        # Determine health status
        if age_difference <= -5:
            health_status = "Excellent"
            message = "Your lifestyle choices are keeping you younger than your years!"
        elif age_difference <= -2:
            health_status = "Good"
            message = "You're doing well! Keep up the healthy habits."
        elif age_difference <= 2:
            health_status = "Average"
            message = "Your inner age matches your actual age."
        elif age_difference <= 5:
            health_status = "Fair"
            message = "Consider improving your lifestyle habits."
        else:
            health_status = "Needs Improvement"
            message = "Your lifestyle may be aging you faster. Time for positive changes!"
        
        # Prepare response
        response = {
            'success': True,
            'predicted_age': round(predicted_age, 1),
            'actual_age': actual_age,
            'age_difference': round(age_difference, 1),
            'health_status': health_status,
            'message': message,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response)
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.route('/download-report', methods=['POST'])
def download_report():
    """Generate and download PDF report"""
    if not REPORTLAB_AVAILABLE:
        return jsonify({'error': 'PDF generation not available in compatibility mode'}), 503
    
    return jsonify({'error': 'PDF generation temporarily disabled in compatibility mode'}), 503

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🧬 Inner Age Prediction System (Compatibility Mode)")
    print("="*60)
    print(f"Python Version: {sys.version}")
    print(f"Running in compatibility mode for Python 3.14")
    print("-"*60)
    
    # Load model
    print("\n📦 Loading ML model...")
    model, encoders = load_model_and_encoders()
    
    if model is None or encoders is None:
        print("\n❌ Failed to load model. Please check model files exist in 'model/' directory.")
        print("Run 'python model/train_model.py' to generate them.")
        sys.exit(1)
    
    print("\n✅ Model and encoders loaded successfully!")
    print("\n🚀 Starting Flask server...")
    print("="*60)
    print(f"📱 App available at: http://localhost:5002")
    print(f"📱 Local network: http://0.0.0.0:5002")
    print("\nAPI Endpoints:")
    print("  GET  /           - Main web interface")
    print("  POST /predict    - Prediction endpoint")
    print("  GET  /health     - Health check")
    print("\n⚠️  PDF generation disabled in compatibility mode")
    print("\nPress Ctrl+C to stop the server.")
    print("="*60 + "\n")
    
    # Run the Flask app
    app.run(debug=False, host='0.0.0.0', port=5002, use_reloader=False)
