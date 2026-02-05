"""
Flask Web Application for Two-Stage Fish Disease Detection
Author: Minor Project-II Team Tia
Description: Uses MobileNetV2 models for binary (Healthy/Diseased) and multi-class disease classification
"""

from flask import Flask, render_template, request, redirect, url_for, flash, send_from_directory
import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image
from werkzeug.utils import secure_filename
import os

# ==================== Configuration ========================

app = Flask(__name__)
app.config['SECRET_KEY'] = 'fish-disease-detection-secret-key-2026'
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}

# Image preprocessing constants
IMG_SIZE = 224

# Disease class names (must match Stage-2 training folder names)
DISEASE_CLASSES = ['bacterial', 'fungal', 'parasitic', 'viral']

# Create uploads directory if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ==================== Model Loading ====================

print("Loading MobileNetV2 model")
try:
    # Load Stage-1 model (Healthy vs Diseased)
    stage1_model = tf.keras.models.load_model('models/stage1_best_model.h5')
    print("Stage-1 model loaded")
    
    # Load Stage-2 model (Disease classification)
    stage2_model = tf.keras.models.load_model('models/stage2_best_model.h5')
    print("Stage-2 model loaded")
    
except Exception as e:
    print(f"Error loading models: {e}")
    raise

# ==================== Helper Functions ====================

def allowed_file(filename):
    """
    Check if uploaded file has an allowed extension
    Args:
        filename: Name of the uploaded file
    Returns:
        Boolean indicating if file type is allowed
    """
    return '.' in filename and \
           filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']


def preprocess_image(img_path):
    """
    Preprocess image for CNN model input
    - Resize to 224x224
    - Convert to array
    - Normalize pixel values (0-1)
    - Add batch dimension
    
    Args:
        img_path: Path to the image file
    Returns:
        Preprocessed image array ready for model prediction
    """
    img = image.load_img(img_path, target_size=(IMG_SIZE, IMG_SIZE))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0  # Normalize to [0, 1]
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    return img_array


def stage1_predict(img_path):
    """
    Stage-1: Binary classification (Healthy vs Diseased)
    
    Note: Model was trained with class mapping {'diseased': 0, 'healthy': 1}
    Therefore, prediction >= 0.5 means Healthy, < 0.5 means Diseased
    
    Args:
        img_path: Path to the image file
    Returns:
        Tuple of (prediction_label, confidence_score)
    """
    img_array = preprocess_image(img_path)
    prediction = stage1_model.predict(img_array, verbose=0)[0][0]
    
    # Class mapping: healthy=1 (>=0.5), diseased=0 (<0.5)
    if prediction >= 0.5:
        return "Healthy", prediction
    else:
        return "Diseased", 1 - prediction  # Return confidence for diseased


def stage2_predict(img_path):
    """
    Stage-2: Multi-class disease classification
    
    Args:
        img_path: Path to the image file
    Returns:
        Tuple of (disease_type, confidence_score)
    """
    img_array = preprocess_image(img_path)
    predictions = stage2_model.predict(img_array, verbose=0)[0]
    
    # Get the disease with highest probability
    disease_index = np.argmax(predictions)
    disease_type = DISEASE_CLASSES[disease_index]
    confidence = predictions[disease_index]
    
    return disease_type, confidence


def predict_fish_health(img_path):
    """
    Two-stage prediction pipeline:
    1. Stage-1: Determine if fish is Healthy or Diseased
    2. Stage-2: If diseased, classify the disease type
    
    Args:
        img_path: Path to the image file
    Returns:
        Dictionary containing prediction results
    """
    # Stage-1 prediction
    stage1_result, stage1_conf = stage1_predict(img_path)
    
    if stage1_result == "Healthy":
        # Fish is healthy - no need for Stage-2
        return {
            "status": "Healthy",
            "label": "Healthy Fish",
            "confidence": round(stage1_conf * 100, 2),
            "disease_type": None
        }
    else:
        # Fish is diseased - proceed to Stage-2
        disease_type, disease_conf = stage2_predict(img_path)
        return {
            "status": "Diseased",
            "label": "Diseased Fish",
            "disease_type": disease_type.capitalize(),
            "confidence": round(disease_conf * 100, 2)
        }

# ==================== Routes ====================

@app.route('/')
def index():
    """
    Home page with image upload form
    """
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """
    Handle image upload and perform two-stage prediction
    """
    # Check if file was uploaded
    if 'file' not in request.files:
        flash('No file uploaded. Please select an image.', 'error')
        return redirect(url_for('index'))
    
    file = request.files['file']
    
    # Check if filename is empty
    if file.filename == '':
        flash('No file selected. Please choose an image.', 'error')
        return redirect(url_for('index'))
    
    # Validate file type
    if file and allowed_file(file.filename):
        try:
            # Save uploaded file securely
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            
            # Perform two-stage prediction
            result = predict_fish_health(filepath)
            
            # Render result page with prediction
            return render_template('result.html', 
                                 result=result, 
                                 filename=filename)
        
        except Exception as e:
            flash(f'Error processing image: {str(e)}', 'error')
            return redirect(url_for('index'))
    
    else:
        flash('Invalid file type. Please upload a JPG, JPEG, or PNG image.', 'error')
        return redirect(url_for('index'))


@app.route('/uploads/<filename>')
def uploaded_file(filename):
    """
    Serve uploaded images
    """
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)


# ==================== Main ====================

if __name__ == '__main__':
    print("\nFish Disease Detection System")
    print("Server starting on http://127.0.0.1:5000\n")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
