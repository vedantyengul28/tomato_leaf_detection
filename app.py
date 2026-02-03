"""
Flask Web Application for Tomato Disease Detection
"""

import os
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
from tensorflow import keras
from tensorflow.keras.preprocessing import image
from datetime import datetime
import cv2

from models import db, User, Prediction

# Configuration
app = Flask(__name__)
app.config['SECRET_KEY'] = 'tomato-disease-detection-secret-key-2024'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///database.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'gif', 'bmp'}

# Initialize extensions
db.init_app(app)
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'

# Model configuration
MODEL_PATH = "tomato_model.h5"
IMG_SIZE = 224
CONFIDENCE_THRESHOLD = 0.60

# Global variables for model and class names
model = None
class_names = []

def load_class_names():
    """Load class names from file"""
    global class_names
    if os.path.exists("class_names.txt"):
        with open("class_names.txt", "r") as f:
            class_names = [line.strip() for line in f.readlines()]
    return class_names

def load_model():
    """Load the trained model"""
    global model
    if os.path.exists(MODEL_PATH):
        model = keras.models.load_model(MODEL_PATH)
        print("Model loaded successfully!")
    else:
        print(f"WARNING: Model file '{MODEL_PATH}' not found!")

@login_manager.user_loader
def load_user(user_id):
    """Load user for Flask-Login"""
    return User.query.get(int(user_id))

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    """Preprocess image for prediction"""
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array

def predict_image(img_path):
    """Predict disease from image with inference logic"""
    if model is None:
        return None
    
    # Preprocess image
    img_array = preprocess_image(img_path)
    
    # Predict
    predictions = model.predict(img_array, verbose=0)
    predicted_class_idx = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class_idx]
    predicted_class = class_names[predicted_class_idx] if class_names else f"Class_{predicted_class_idx}"
    
    # Apply inference logic
    if predicted_class == "Not_Tomato" or confidence < CONFIDENCE_THRESHOLD:
        result = "This is NOT a tomato leaf or tomato fruit"
        is_tomato = False
    else:
        result = f"Tomato disease detected: {predicted_class}"
        is_tomato = True
    
    return {
        'predicted_class': predicted_class,
        'confidence': float(confidence),
        'result': result,
        'is_tomato': is_tomato,
        'all_predictions': {class_names[i]: float(predictions[0][i]) for i in range(len(class_names))} if class_names else {}
    }

@app.route('/')
def index():
    """Redirect to login"""
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login page"""
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            login_user(user)
            flash('Login successful!', 'success')
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password', 'error')
    
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    """Logout"""
    logout_user()
    flash('You have been logged out', 'info')
    return redirect(url_for('login'))

@app.route('/dashboard')
@login_required
def dashboard():
    """Dashboard page"""
    # Get recent predictions
    recent_predictions = Prediction.query.order_by(Prediction.timestamp.desc()).limit(10).all()
    
    # Statistics
    total_predictions = Prediction.query.count()
    tomato_predictions = Prediction.query.filter_by(is_tomato=True).count()
    not_tomato_predictions = Prediction.query.filter_by(is_tomato=False).count()
    
    stats = {
        'total': total_predictions,
        'tomato': tomato_predictions,
        'not_tomato': not_tomato_predictions
    }
    
    return render_template('dashboard.html', 
                         recent_predictions=recent_predictions,
                         stats=stats)

@app.route('/upload', methods=['GET', 'POST'])
@login_required
def upload():
    """Image upload and prediction page"""
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file selected', 'error')
            return redirect(request.url)
        
        file = request.files['file']
        
        if file.filename == '':
            flash('No file selected', 'error')
            return redirect(request.url)
        
        if file and allowed_file(file.filename):
            # Secure filename and save
            filename = secure_filename(file.filename)
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
            filename = timestamp + filename
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            
            # Create uploads directory if it doesn't exist
            os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
            
            file.save(filepath)
            
            # Predict
            if model is None:
                flash('Model not loaded. Please ensure tomato_model.h5 exists.', 'error')
                return redirect(request.url)
            
            result = predict_image(filepath)
            
            if result:
                # Save prediction to database
                prediction = Prediction(
                    image_path=filename,
                    predicted_class=result['predicted_class'],
                    confidence=result['confidence'],
                    result=result['result'],
                    is_tomato=result['is_tomato']
                )
                db.session.add(prediction)
                db.session.commit()
                
                return render_template('results.html', 
                                     result=result,
                                     image_path=filename)
            else:
                flash('Prediction failed', 'error')
                return redirect(request.url)
        else:
            flash('Invalid file type. Allowed: PNG, JPG, JPEG, GIF, BMP', 'error')
            return redirect(request.url)
    
    return render_template('upload.html')

@app.route('/history')
@login_required
def history():
    """Prediction history page"""
    page = request.args.get('page', 1, type=int)
    per_page = 20
    
    predictions = Prediction.query.order_by(Prediction.timestamp.desc()).paginate(
        page=page, per_page=per_page, error_out=False
    )
    
    return render_template('history.html', predictions=predictions)

@app.route('/api/predict', methods=['POST'])
@login_required
def api_predict():
    """API endpoint for predictions"""
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    
    file = request.files['file']
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_')
        filename = timestamp + filename
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
        file.save(filepath)
        
        if model is None:
            return jsonify({'error': 'Model not loaded'}), 500
        
        result = predict_image(filepath)
        
        if result:
            # Save to database
            prediction = Prediction(
                image_path=filename,
                predicted_class=result['predicted_class'],
                confidence=result['confidence'],
                result=result['result'],
                is_tomato=result['is_tomato']
            )
            db.session.add(prediction)
            db.session.commit()
            
            return jsonify(result)
    
    return jsonify({'error': 'Invalid file'}), 400

def init_db():
    """Initialize database and create admin user"""
    with app.app_context():
        # Create tables
        db.create_all()
        
        # Create admin user if it doesn't exist
        admin = User.query.filter_by(username='admin').first()
        if not admin:
            admin = User(username='admin')
            admin.set_password('admin123')  # Change this in production!
            db.session.add(admin)
            db.session.commit()
            print("Admin user created: username='admin', password='admin123'")

if __name__ == '__main__':
    # Create uploads directory
    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    
    # Load model and class names
    print("Loading model and class names...")
    load_model()
    load_class_names()
    
    # Initialize database
    init_db()
    
    print("\nStarting Flask application...")
    print("Access the web portal at: http://localhost:5000")
    print("Default credentials: admin / admin123")
    
    app.run(debug=True, host='0.0.0.0', port=5000)


