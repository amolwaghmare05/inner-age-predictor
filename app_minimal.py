"""
Minimal Flask server to at least view the interface
"""

from flask import Flask, render_template

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🧬 Inner Age Prediction - UI Preview Mode")
    print("="*60)
    print("\n⚠️  Running in UI preview mode only")
    print("   Predictions are NOT available due to Python 3.14 compatibility")
    print("   Please install Python 3.11 or 3.12 for full functionality")
    print("\n📱 Interface available at: http://localhost:5002")
    print("\nPress Ctrl+C to stop the server.")
    print("="*60 + "\n")
    
    app.run(debug=False, host='0.0.0.0', port=5002, use_reloader=False)
