"""
Inner Age Prediction Flask Backend
This Flask app provides a REST API to predict inner age based on lifestyle inputs.
"""

from flask import Flask, request, jsonify, render_template, send_file, make_response
from flask_cors import CORS
import joblib
import numpy as np
import pandas as pd
import os
from datetime import datetime
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.graphics.shapes import Drawing
from reportlab.graphics.charts.piecharts import Pie
from reportlab.graphics.charts.barcharts import VerticalBarChart
from io import BytesIO
import tempfile

app = Flask(__name__)
CORS(app)  # Enable CORS for all domains

# Global variables to store model and encoders
model = None
encoders = None

def load_model_and_encoders():
    """
    Load the trained model and encoders from pickle files
    
    Returns:
        tuple: (model, encoders) or (None, None) if loading fails
    """
    try:
        model_path = os.path.join('model', 'inner_age_model.pkl')
        encoders_path = os.path.join('model', 'encoders.pkl')
        
        if not os.path.exists(model_path):
            print(f"Model file not found: {model_path}")
            return None, None
        
        if not os.path.exists(encoders_path):
            print(f"Encoders file not found: {encoders_path}")
            return None, None
        
        model = joblib.load(model_path)
        encoders = joblib.load(encoders_path)
        
        print("Model and encoders loaded successfully!")
        return model, encoders
        
    except Exception as e:
        print(f"Error loading model and encoders: {str(e)}")
        return None, None

def validate_input_data(data):
    """
    Validate input data and return errors if any
    
    Args:
        data (dict): Input data from request
    
    Returns:
        list: List of validation errors
    """
    errors = []
    
    # Define validation rules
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
    
    # Optional fields
    optional_fields = {
        'existing_diseases': {'type': str}  # Can be empty, comma-separated disease list, or 'none'
    }
    
    # Check for missing fields
    for field in required_fields:
        if field not in data:
            errors.append(f"Missing required field: {field}")
            continue
        
        value = data[field]
        rules = required_fields[field]
        
        # Check data type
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
            else:
                errors.append(f"Field '{field}' has invalid type")
                continue
        
        # Check range constraints
        if 'min' in rules and data[field] < rules['min']:
            errors.append(f"Field '{field}' must be >= {rules['min']}")
        
        if 'max' in rules and data[field] > rules['max']:
            errors.append(f"Field '{field}' must be <= {rules['max']}")
        
        # Check options constraints
        if 'options' in rules and data[field] not in rules['options']:
            errors.append(f"Field '{field}' must be one of: {rules['options']}")
    
    # Validate optional fields
    for field, rules in optional_fields.items():
        if field in data:
            value = data[field]
            
            # Type validation for optional fields
            if not isinstance(value, rules['type']):
                if rules['type'] == str:
                    data[field] = str(value)  # Convert to string if needed
    
    # Ensure existing_diseases field exists with default value
    if 'existing_diseases' not in data:
        data['existing_diseases'] = ''
    
    return errors

def get_feature_importance(model, processed_input, original_data):
    """
    Get feature importance for the prediction
    
    Args:
        model: Trained model
        processed_input: Processed input array
        original_data: Original input data
    
    Returns:
        list: Feature importance with names and impacts
    """
    try:
        # Get feature importances from the model
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        else:
            # For models without feature_importances_, use permutation importance approximation
            baseline_pred = model.predict(processed_input)[0]
            importances = []
            
            for i in range(processed_input.shape[1]):
                # Perturb feature and measure change
                perturbed_input = processed_input.copy()
                perturbed_input[0, i] *= 1.1  # 10% change
                perturbed_pred = model.predict(perturbed_input)[0]
                importance = abs(perturbed_pred - baseline_pred)
                importances.append(importance)
            
            importances = np.array(importances)
        
        # Feature names in order
        feature_names = [
            'Age', 'Sleep Hours', 'Exercise Frequency', 'Diet Quality',
            'Smoking', 'Alcohol', 'Stress Level', 'Chronic Diseases',
            'BMI', 'Screen Time', 'Water Intake', 'Mental Health'
        ]
        
        # Create feature importance list
        feature_importance = []
        for i, (name, importance) in enumerate(zip(feature_names, importances)):
            if importance > 0.01:  # Only include significant features
                feature_importance.append({
                    'name': name,
                    'importance': round(float(importance), 3),
                    'impact': 'high' if importance > np.mean(importances) else 'medium'
                })
        
        # Sort by importance
        feature_importance.sort(key=lambda x: x['importance'], reverse=True)
        
        return feature_importance[:6]  # Top 6 features
        
    except Exception as e:
        print(f"Error calculating feature importance: {e}")
        return []

def generate_improvement_suggestions(data, predicted_age, actual_age):
    """
    Generate personalized improvement suggestions
    
    Args:
        data: User input data
        predicted_age: Predicted inner age
        actual_age: Actual age
    
    Returns:
        list: Improvement suggestions with potential impact
    """
    suggestions = []
    
    try:
        # Sleep improvement
        sleep_hours = float(data.get('sleep_hours', 7))
        if sleep_hours < 7:
            impact = (7 - sleep_hours) * 0.8  # Rough estimate
            suggestions.append({
                'category': 'Sleep',
                'icon': '😴',
                'suggestion': f'Increase sleep from {sleep_hours} to 7-8 hours nightly',
                'potential_improvement': round(impact, 1),
                'priority': 'high' if impact > 1 else 'medium'
            })
        elif sleep_hours > 9:
            suggestions.append({
                'category': 'Sleep',
                'icon': '😴',
                'suggestion': 'Optimize sleep to 7-8 hours (too much sleep can age you)',
                'potential_improvement': 0.5,
                'priority': 'medium'
            })
        
        # Exercise improvement
        exercise = data.get('exercise_frequency', 'rarely')
        if exercise == 'rarely':
            suggestions.append({
                'category': 'Exercise',
                'icon': '💪',
                'suggestion': 'Add regular exercise (3-4 times per week)',
                'potential_improvement': 2.5,
                'priority': 'high'
            })
        elif exercise == 'weekly':
            suggestions.append({
                'category': 'Exercise',
                'icon': '💪',
                'suggestion': 'Increase exercise frequency to daily for optimal health',
                'potential_improvement': 1.2,
                'priority': 'medium'
            })
        
        # Diet improvement
        diet_quality = int(data.get('diet_quality', 3))
        if diet_quality < 4:
            impact = (4 - diet_quality) * 0.7
            suggestions.append({
                'category': 'Diet',
                'icon': '🥗',
                'suggestion': f'Improve diet quality with more fruits, vegetables, and whole foods',
                'potential_improvement': round(impact, 1),
                'priority': 'high' if diet_quality < 3 else 'medium'
            })
        
        # Stress reduction
        stress_level = int(data.get('stress_level', 3))
        if stress_level > 3:
            impact = (stress_level - 3) * 1.2
            suggestions.append({
                'category': 'Stress',
                'icon': '🧘',
                'suggestion': f'Reduce stress through meditation, yoga, or relaxation techniques',
                'potential_improvement': round(impact, 1),
                'priority': 'high' if stress_level > 4 else 'medium'
            })
        
        # BMI optimization
        bmi = float(data.get('bmi', 22))
        if bmi > 25:
            suggestions.append({
                'category': 'Weight',
                'icon': '⚖️',
                'suggestion': f'Achieve healthy BMI (18.5-24.9) through diet and exercise',
                'potential_improvement': (bmi - 24) * 0.3,
                'priority': 'high' if bmi > 30 else 'medium'
            })
        elif bmi < 18.5:
            suggestions.append({
                'category': 'Weight',
                'icon': '⚖️',
                'suggestion': 'Gain healthy weight to reach optimal BMI range',
                'potential_improvement': 1.0,
                'priority': 'medium'
            })
        
        # Screen time reduction
        screen_time = float(data.get('screen_time', 8))
        if screen_time > 8:
            impact = (screen_time - 8) * 0.2
            suggestions.append({
                'category': 'Digital Health',
                'icon': '📱',
                'suggestion': f'Reduce screen time from {screen_time} to 6-8 hours daily',
                'potential_improvement': round(impact, 1),
                'priority': 'medium'
            })
        
        # Water intake
        water_intake = float(data.get('water_intake', 2))
        if water_intake < 2:
            suggestions.append({
                'category': 'Hydration',
                'icon': '💧',
                'suggestion': f'Increase water intake to 2-3 liters daily',
                'potential_improvement': (2 - water_intake) * 0.5,
                'priority': 'medium'
            })
        
        # Mental health
        mental_health = int(data.get('mental_health', 3))
        if mental_health < 4:
            impact = (4 - mental_health) * 0.8
            suggestions.append({
                'category': 'Mental Health',
                'icon': '🧠',
                'suggestion': 'Focus on mental well-being through therapy, social connections, or hobbies',
                'potential_improvement': round(impact, 1),
                'priority': 'high' if mental_health < 3 else 'medium'
            })
        
        # Smoking cessation
        if data.get('smoking') == 'yes':
            suggestions.append({
                'category': 'Lifestyle',
                'icon': '🚭',
                'suggestion': 'Quit smoking for immediate and long-term health benefits',
                'potential_improvement': 3.5,
                'priority': 'critical'
            })
        
        # Alcohol moderation
        alcohol = data.get('alcohol', 'never')
        if alcohol == 'regularly':
            suggestions.append({
                'category': 'Lifestyle',
                'icon': '🍷',
                'suggestion': 'Reduce alcohol consumption to occasional or moderate levels',
                'potential_improvement': 1.5,
                'priority': 'high'
            })
        
        # Chronic disease management
        diseases = data.get('existing_diseases', '')
        if diseases and diseases != 'none' and diseases != '':
            disease_list = diseases.split(',') if ',' in diseases else [diseases]
            high_impact_diseases = [
                'diabetes_type1', 'diabetes_type2', 'heart_disease', 'hypertension',
                'coronary_artery_disease', 'heart_failure', 'copd', 'sleep_apnea'
            ]
            
            has_high_impact = any(d in high_impact_diseases for d in disease_list)
            if has_high_impact:
                suggestions.append({
                    'category': 'Medical Management',
                    'icon': '🏥',
                    'suggestion': 'Work closely with healthcare providers for optimal disease management',
                    'potential_improvement': 2.0,
                    'priority': 'high'
                })
        
        # Sort suggestions by potential improvement (highest first)
        suggestions.sort(key=lambda x: x['potential_improvement'], reverse=True)
        
        # Return top 5 suggestions
        return suggestions[:5]
        
    except Exception as e:
        print(f"Error generating suggestions: {e}")
        return []

def preprocess_input(data, encoders):
    """
    Preprocess input data for model prediction
    
    Args:
        data (dict): Raw input data
        encoders (dict): Label encoders for categorical variables
    
    Returns:
        np.array: Processed input array ready for prediction
    """
    # Create a DataFrame with the input data
    df = pd.DataFrame([data])
    
    # Handle multiple diseases selection
    existing_diseases_value = data.get('existing_diseases', '')
    if existing_diseases_value and existing_diseases_value != 'none':
        # If multiple diseases selected, treat as 'yes' for the model
        df['existing_diseases'] = 'yes'
    else:
        df['existing_diseases'] = 'no'
    
    # Encode categorical variables using the trained encoders
    categorical_columns = ['exercise_frequency', 'smoking', 'alcohol', 'existing_diseases']
    
    for column in categorical_columns:
        if column in encoders:
            # Handle unknown categories by mapping to the most frequent class
            try:
                df[column] = encoders[column].transform(df[column])
            except ValueError as e:
                # If unknown category, use the first class as default
                print(f"Unknown category in {column}: {df[column].iloc[0]}, using default")
                df[column] = 0
    
    # Ensure the feature order matches training data
    expected_columns = [
        'actual_age', 'sleep_hours', 'exercise_frequency', 'diet_quality',
        'smoking', 'alcohol', 'stress_level', 'existing_diseases',
        'bmi', 'screen_time', 'water_intake', 'mental_health'
    ]
    
    # Reorder columns to match training data
    df = df[expected_columns]
    
    return df.values

@app.route('/')
def home():
    """
    Serve the main HTML page
    """
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict inner age based on input features
    
    Returns:
        JSON response with prediction or error message
    """
    try:
        # Check if model and encoders are loaded
        if model is None or encoders is None:
            return jsonify({
                'error': 'Model not loaded. Please train the model first.',
                'success': False
            }), 500
        
        # Get JSON data from request
        data = request.get_json()
        
        # Debug: Print received data
        print("\n=== DEBUG: Received data ===")
        print(f"Data type: {type(data)}")
        print(f"Data content: {data}")
        if data:
            print("Available keys:", list(data.keys()))
        print("============================\n")
        
        if not data:
            return jsonify({
                'error': 'No JSON data provided',
                'success': False
            }), 400
        
        # Validate input data
        validation_errors = validate_input_data(data)
        
        # Debug: Print validation results
        print(f"\n=== DEBUG: Validation ===")
        print(f"Validation errors: {validation_errors}")
        print("========================\n")
        
        if validation_errors:
            return jsonify({
                'error': 'Validation failed',
                'details': validation_errors,
                'success': False
            }), 400
        
        # Preprocess input data
        processed_input = preprocess_input(data, encoders)
        
        # Make prediction
        predicted_inner_age = model.predict(processed_input)[0]
        
        # Round to 1 decimal place
        predicted_inner_age = round(predicted_inner_age, 1)
        
        # Calculate age difference
        actual_age = float(data['actual_age'])
        age_difference = predicted_inner_age - actual_age
        
        # Determine health status based on age difference
        if age_difference <= -5:
            health_status = "Excellent"
            status_message = "Your lifestyle is keeping you very young!"
        elif age_difference <= -2:
            health_status = "Good"
            status_message = "You're aging slower than average. Keep it up!"
        elif age_difference <= 2:
            health_status = "Average"
            status_message = "Your inner age matches your chronological age."
        elif age_difference <= 5:
            health_status = "Below Average"
            status_message = "Consider improving your lifestyle habits."
        else:
            health_status = "Poor"
            status_message = "Your lifestyle is accelerating aging. Time for changes!"
        
        # Get feature importance and improvement suggestions
        feature_importance = get_feature_importance(model, processed_input, data)
        improvement_suggestions = generate_improvement_suggestions(data, predicted_inner_age, actual_age)
        
        # Create response
        response = {
            'success': True,
            'predicted_inner_age': predicted_inner_age,
            'actual_age': actual_age,
            'age_difference': round(age_difference, 1),
            'health_status': health_status,
            'status_message': status_message,
            'feature_importance': feature_importance,
            'improvement_suggestions': improvement_suggestions,
            'timestamp': datetime.now().isoformat()
        }
        
        return jsonify(response), 200
        
    except Exception as e:
        print(f"Prediction error: {str(e)}")
        return jsonify({
            'error': f'Internal server error: {str(e)}',
            'success': False
        }), 500

@app.route('/health', methods=['GET'])
def health_check():
    """
    Health check endpoint
    """
    model_status = "loaded" if model is not None else "not loaded"
    encoders_status = "loaded" if encoders is not None else "not loaded"
    
    return jsonify({
        'status': 'healthy',
        'model_status': model_status,
        'encoders_status': encoders_status,
        'timestamp': datetime.now().isoformat()
    }), 200

@app.errorhandler(404)
def not_found(error):
    """
    Handle 404 errors
    """
    return jsonify({
        'error': 'Endpoint not found',
        'success': False
    }), 404

@app.errorhandler(405)
def method_not_allowed(error):
    """
    Handle 405 errors
    """
    return jsonify({
        'error': 'Method not allowed',
        'success': False
    }), 405

def generate_pdf_report(prediction_data, user_data):
    """
    Generate a comprehensive PDF report
    """
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, rightMargin=72, leftMargin=72, topMargin=72, bottomMargin=18)
    
    # Get styles
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#2c3e50'),
        spaceAfter=30,
        alignment=1  # Center alignment
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#34495e'),
        spaceBefore=20,
        spaceAfter=10
    )
    
    # Build content
    content = []
    
    # Title
    content.append(Paragraph("🧬 Inner Age Assessment Report", title_style))
    content.append(Spacer(1, 20))
    
    # Report Info
    report_date = datetime.now().strftime("%B %d, %Y at %I:%M %p")
    content.append(Paragraph(f"<b>Report Generated:</b> {report_date}", styles['Normal']))
    content.append(Spacer(1, 20))
    
    # Executive Summary
    content.append(Paragraph("📊 Executive Summary", heading_style))
    
    predicted_age = prediction_data['predicted_inner_age']
    actual_age = prediction_data['actual_age']
    age_diff = prediction_data['age_difference']
    health_status = prediction_data['health_status']
    
    summary_data = [
        ['Metric', 'Value', 'Status'],
        ['Actual Age', f"{actual_age} years", ''],
        ['Predicted Inner Age', f"{predicted_age} years", ''],
        ['Age Difference', f"{'+' if age_diff > 0 else ''}{age_diff} years", 
         '🟢 Younger' if age_diff < 0 else '🟡 Same' if age_diff == 0 else '🔴 Older'],
        ['Health Status', health_status, prediction_data['status_message']]
    ]
    
    summary_table = Table(summary_data, colWidths=[2*inch, 1.5*inch, 2.5*inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#667eea')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    
    content.append(summary_table)
    content.append(Spacer(1, 30))
    
    # Feature Importance
    if 'feature_importance' in prediction_data:
        content.append(Paragraph("📈 Key Factors Affecting Your Inner Age", heading_style))
        
        importance_data = [['Factor', 'Impact Level', 'Importance %']]
        for feature in prediction_data['feature_importance'][:6]:
            importance_pct = round(feature['importance'] * 100, 1)
            impact_emoji = '🔴 High' if feature['impact'] == 'high' else '🟡 Medium'
            importance_data.append([feature['name'], impact_emoji, f"{importance_pct}%"])
        
        importance_table = Table(importance_data, colWidths=[2.5*inch, 1.5*inch, 1.5*inch])
        importance_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e74c3c')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 11),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffeaa7')),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        content.append(importance_table)
        content.append(Spacer(1, 30))
    
    # Improvement Suggestions
    if 'improvement_suggestions' in prediction_data:
        content.append(Paragraph("💡 Personalized Improvement Plan", heading_style))
        
        for i, suggestion in enumerate(prediction_data['improvement_suggestions'][:5], 1):
            priority_color = {
                'critical': '🔴 CRITICAL',
                'high': '🟠 HIGH', 
                'medium': '🟡 MEDIUM',
                'low': '🟢 LOW'
            }.get(suggestion['priority'], '🟡 MEDIUM')
            
            suggestion_text = f"""
            <b>{i}. {suggestion['category']}</b> ({priority_color} Priority)<br/>
            <i>Recommendation:</i> {suggestion['suggestion']}<br/>
            <i>Potential Impact:</i> Could reduce your inner age by {suggestion['potential_improvement']} years
            """
            
            content.append(Paragraph(suggestion_text, styles['Normal']))
            content.append(Spacer(1, 15))
    
    # Lifestyle Assessment
    content.append(Paragraph("📋 Your Lifestyle Assessment", heading_style))
    
    lifestyle_data = [
        ['Category', 'Your Input', 'Recommendation'],
        ['Age', f"{user_data.get('actual_age', 'N/A')} years", 'Age is just a number!'],
        ['BMI', f"{user_data.get('bmi', 'N/A')}", 'Optimal range: 18.5-24.9'],
        ['Sleep', f"{user_data.get('sleep_hours', 'N/A')} hours/night", 'Aim for 7-9 hours'],
        ['Exercise', user_data.get('exercise_frequency', 'N/A').replace('_', ' ').title(), 'Regular activity is key'],
        ['Diet Quality', f"Level {user_data.get('diet_quality', 'N/A')}/5", 'Focus on whole foods'],
        ['Stress Level', f"Level {user_data.get('stress_level', 'N/A')}/5", 'Manage through relaxation'],
        ['Water Intake', f"{user_data.get('water_intake', 'N/A')} L/day", 'Aim for 2-3 liters daily'],
        ['Screen Time', f"{user_data.get('screen_time', 'N/A')} hours/day", 'Take regular breaks'],
        ['Smoking', user_data.get('smoking', 'N/A').title(), 'Avoid all tobacco products'],
        ['Alcohol', user_data.get('alcohol', 'N/A').replace('_', ' ').title(), 'Moderate consumption']
    ]
    
    lifestyle_table = Table(lifestyle_data, colWidths=[2*inch, 1.5*inch, 2.5*inch])
    lifestyle_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#27ae60')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 11),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#d5f4e6')),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('VALIGN', (0, 0), (-1, -1), 'TOP')
    ]))
    
    content.append(lifestyle_table)
    content.append(Spacer(1, 30))
    
    # Health Conditions
    diseases = user_data.get('existing_diseases', '').split(',') if user_data.get('existing_diseases') else []
    if diseases and diseases != [''] and diseases != ['none']:
        content.append(Paragraph("🏥 Reported Health Conditions", heading_style))
        diseases_text = "• " + "<br/>• ".join([d.replace('_', ' ').title() for d in diseases if d])
        content.append(Paragraph(diseases_text, styles['Normal']))
        content.append(Spacer(1, 20))
    
    # Disclaimer
    content.append(Paragraph("⚠️ Important Disclaimer", heading_style))
    disclaimer_text = """
    This assessment is for educational and informational purposes only. It should not be considered 
    as medical advice, diagnosis, or treatment recommendation. The predictions are based on lifestyle 
    factors and statistical models, not comprehensive medical evaluation. Always consult with 
    qualified healthcare professionals for medical decisions and health concerns.
    """
    content.append(Paragraph(disclaimer_text, styles['Normal']))
    
    # Build PDF
    doc.build(content)
    buffer.seek(0)
    return buffer

@app.route('/download-report', methods=['POST'])
def download_report():
    """
    Generate and download PDF report
    """
    try:
        data = request.get_json()
        
        if not data or 'prediction_data' not in data or 'user_data' not in data:
            return jsonify({'error': 'Missing report data'}), 400
        
        # Generate PDF
        pdf_buffer = generate_pdf_report(data['prediction_data'], data['user_data'])
        
        # Create response
        response = make_response(pdf_buffer.getvalue())
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = f'attachment; filename="Inner_Age_Report_{datetime.now().strftime("%Y%m%d_%H%M%S")}.pdf"'
        
        return response
        
    except Exception as e:
        print(f"Error generating PDF report: {str(e)}")
        return jsonify({'error': f'Failed to generate report: {str(e)}'}), 500

if __name__ == '__main__':
    print("=== Inner Age Prediction Flask App ===")
    print("Loading model and encoders...")
    
    # Load model and encoders
    model, encoders = load_model_and_encoders()
    
    if model is None or encoders is None:
        print("❌ Failed to load model and encoders!")
        print("Please run 'python model/train_model.py' first to train the model.")
        exit(1)
    
    print("✅ Model and encoders loaded successfully!")
    print("\nStarting Flask server...")
    print("App will be available at: http://localhost:5002")
    print("\nAPI Endpoints:")
    print("- GET  /           - Main web interface")
    print("- POST /predict    - Prediction endpoint")
    print("- POST /download-report - PDF report generation")
    print("- GET  /health     - Health check")
    print("\nPress Ctrl+C to stop the server.")
    
    # Run the Flask app on port 5002 to avoid conflicts
    app.run(debug=True, host='0.0.0.0', port=5002)