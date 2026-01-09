# 🧬 Inner Age Prediction System

A Machine Learning-powered web application that predicts your "inner age" based on lifestyle and health factors. Your inner age might be different from your chronological age depending on how healthy your lifestyle choices are!

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![Flask](https://img.shields.io/badge/Flask-2.0+-green.svg)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 What This Project Does

The Inner Age Prediction System uses a **Random Forest Regressor** trained on lifestyle and health data to predict your biological age. It considers factors like:

- Sleep patterns and quality
- Exercise frequency and physical activity
- Diet quality and nutrition
- Mental health and stress levels
- Health habits (smoking, alcohol consumption)
- Medical history and existing conditions
- Body mass index and physical metrics

## 🌟 Features

- **🤖 Machine Learning Model**: Random Forest Regressor trained on 500+ synthetic data samples
- **🌐 Web Interface**: Clean, responsive HTML/CSS/JavaScript frontend
- **📊 Real-time Predictions**: Get your inner age instantly
- **💡 Health Insights**: Receive personalized feedback based on your results
- **📱 Mobile Friendly**: Responsive design works on all devices
- **🔍 Input Validation**: Smart form validation with helpful hints
- **📈 Health Status Classification**: Get categorized health assessment

## 🏗️ Project Structure

```
inner_age_project/
├── app.py                    # Flask backend server
├── model/
│   ├── train_model.py       # ML model training script
│   ├── inner_age_model.pkl  # Trained model (generated)
│   └── encoders.pkl         # Feature encoders (generated)
├── templates/
│   └── index.html          # Frontend HTML interface
├── static/
│   └── style.css           # CSS styling
├── requirements.txt         # Python dependencies
└── README.md               # This file
```

## 🚀 Quick Start Guide

### Prerequisites

- Python 3.8 or higher
- pip (Python package installer)

### 1. Clone or Download the Project

```bash
# If using git
git clone <repository-url>
cd inner_age_project

# Or download and extract the ZIP file
```

### 2. Create a Virtual Environment (Recommended)

```bash
# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the Machine Learning Model

```bash
cd model
python train_model.py
cd ..
```

This will:
- Generate 500 synthetic training samples
- Train a Random Forest model
- Save the model as `inner_age_model.pkl`
- Save feature encoders as `encoders.pkl`

### 5. Start the Flask Server

```bash
python app.py
```

### 6. Open Your Browser

Navigate to: **http://localhost:5000**

🎉 **You're ready to discover your inner age!**

## 📋 How to Use the Application

1. **Fill out the lifestyle assessment form** with honest information about:
   - Your current age and BMI
   - Sleep habits and screen time
   - Exercise frequency and diet quality
   - Stress levels and mental health status
   - Health habits like smoking and alcohol consumption
   - Existing medical conditions

2. **Click "Predict My Inner Age"** to get your results

3. **Review your results** which include:
   - Your predicted inner age
   - Comparison with your actual age
   - Health status classification
   - Personalized recommendations

4. **Share your results** or take the test again with different inputs

## 🧠 Understanding the Machine Learning Model

### Dataset Features

The model is trained on 12 key features:

| Feature | Type | Description |
|---------|------|-------------|
| `actual_age` | Numerical | Chronological age (20-80) |
| `sleep_hours` | Numerical | Average sleep per night (4-12) |
| `exercise_frequency` | Categorical | daily/weekly/rarely |
| `diet_quality` | Ordinal | 1-5 scale (1=poor, 5=excellent) |
| `smoking` | Binary | yes/no |
| `alcohol` | Categorical | never/occasionally/regularly |
| `stress_level` | Ordinal | 1-5 scale (1=low, 5=high) |
| `existing_diseases` | Binary | yes/no |
| `bmi` | Numerical | Body Mass Index (18-35) |
| `screen_time` | Numerical | Hours per day (1-16) |
| `water_intake` | Numerical | Liters per day (1-5) |
| `mental_health` | Ordinal | 1-5 scale (1=poor, 5=excellent) |

### Model Performance

- **Algorithm**: Random Forest Regressor
- **Training Samples**: 500 synthetic samples
- **Expected R² Score**: ~0.85-0.95
- **Expected MAE**: ~2-4 years

### How Inner Age is Calculated

The synthetic dataset creates realistic inner ages by applying lifestyle adjustments:

- **Positive Impact** (reduces inner age):
  - Regular exercise, good sleep (7-8 hours)
  - Healthy diet, no smoking
  - Low stress, good mental health
  - Adequate water intake

- **Negative Impact** (increases inner age):
  - Sedentary lifestyle, poor sleep
  - Smoking, excessive alcohol
  - High stress, poor diet
  - Existing chronic diseases

## 🔧 API Reference

### Health Check Endpoint

```http
GET /health
```

**Response:**
```json
{
  "status": "healthy",
  "model_status": "loaded",
  "encoders_status": "loaded",
  "timestamp": "2025-10-13T10:30:00"
}
```

### Prediction Endpoint

```http
POST /predict
Content-Type: application/json
```

**Request Body:**
```json
{
  "actual_age": 35,
  "sleep_hours": 7.5,
  "exercise_frequency": "weekly",
  "diet_quality": 4,
  "smoking": "no",
  "alcohol": "occasionally",
  "stress_level": 3,
  "existing_diseases": "no",
  "bmi": 23.5,
  "screen_time": 6.0,
  "water_intake": 2.5,
  "mental_health": 4
}
```

**Response:**
```json
{
  "success": true,
  "predicted_inner_age": 32.1,
  "actual_age": 35,
  "age_difference": -2.9,
  "health_status": "Good",
  "status_message": "You're aging slower than average. Keep it up!",
  "timestamp": "2025-10-13T10:30:00"
}
```

## 🎨 Customization Options

### Modify the Model

1. **Adjust training parameters** in `model/train_model.py`:
   ```python
   model = RandomForestRegressor(
       n_estimators=200,  # Increase for better accuracy
       max_depth=15,      # Adjust model complexity
       random_state=42
   )
   ```

2. **Add new features** by modifying the `generate_synthetic_data()` function

3. **Change the inner age calculation logic** in the same function

### Customize the Frontend

1. **Modify styling** in `static/style.css`
2. **Add new form fields** in `templates/index.html`
3. **Update validation rules** in the JavaScript section

### Extend the Backend

1. **Add new endpoints** in `app.py`
2. **Implement data logging** for user predictions
3. **Add authentication** or user accounts
4. **Create prediction history** features

## 🔍 Troubleshooting

### Common Issues

**Problem**: "Model not loaded" error
- **Solution**: Make sure you've run `python model/train_model.py` first

**Problem**: Import errors when starting Flask
- **Solution**: Check that all dependencies are installed: `pip install -r requirements.txt`

**Problem**: Port 5000 already in use
- **Solution**: Change the port in `app.py`: `app.run(port=5001)`

**Problem**: Form validation errors
- **Solution**: Ensure all fields are filled with values within the specified ranges

### Debug Mode

To enable debug mode, modify `app.py`:
```python
app.run(debug=True, host='0.0.0.0', port=5000)
```

## 🔮 Future Enhancements

Some ideas for extending this project:

1. **📊 Data Visualization**: Add charts showing feature importance and predictions
2. **💾 Database Integration**: Store user data and prediction history
3. **👥 User Accounts**: Allow users to track progress over time
4. **📈 Advanced Analytics**: Compare users anonymously, show statistics
5. **🤖 Better ML Models**: Experiment with XGBoost, Neural Networks
6. **📱 Mobile App**: Create native mobile applications
7. **🔔 Health Recommendations**: Provide personalized improvement suggestions
8. **🏥 Medical Integration**: Connect with health APIs or wearable devices

## 📊 Model Validation

To validate model performance:

```bash
# Run the training script with validation
cd model
python train_model.py
```

The script outputs:
- R² Score (coefficient of determination)
- Mean Absolute Error (MAE) in years
- Feature importance rankings
- Training/testing split information

## ⚠️ Important Disclaimers

- **Educational Purpose Only**: This tool is for demonstration and educational purposes
- **Not Medical Advice**: Results should not replace professional medical consultation
- **Synthetic Data**: The model is trained on synthetic data, not real medical data
- **Entertainment Value**: Treat predictions as estimates, not definitive health assessments

## 📝 License

This project is licensed under the MIT License - see below for details:

```
MIT License

Copyright (c) 2025 Inner Age Prediction System

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## 🤝 Contributing

Contributions are welcome! Please feel free to:

1. Fork the project
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📞 Support

If you encounter any issues or have questions:

1. Check the troubleshooting section above
2. Review the code comments for implementation details
3. Open an issue on the project repository
4. Ensure you're using Python 3.8+ and have all dependencies installed

---

**Built with ❤️ using Python, Flask, and Scikit-learn**

*Discover your inner age and take control of your health journey!* 🌟