from flask import Flask, render_template, request
import tensorflow as tf
import numpy as np
from PIL import Image
from gemini_helper import generate_medical_report
from gradcam_helper import make_gradcam_heatmap, create_gradcam_image, get_last_conv_layer_name
import os
import base64
from io import BytesIO

app = Flask(__name__)

# Define model paths
MODEL_DIR = "models"
XRAY_MODEL_PATH = os.path.join(MODEL_DIR, "fracture_model_resnet50.h5")
MRI_MODEL_PATH = os.path.join(MODEL_DIR, "best_mri_model.h5")
CT_MODEL_PATH = os.path.join(MODEL_DIR, "ct_scan_final_best.h5")

# Create models directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# Load models
try:
    xray_model = tf.keras.models.load_model(XRAY_MODEL_PATH)
    print("[OK] X-Ray model loaded successfully")
except Exception as e:
    print(f"[ERROR] Error loading X-Ray model: {e}")
    xray_model = None

try:
    mri_model = tf.keras.models.load_model(MRI_MODEL_PATH)
    print("[OK] MRI model loaded successfully")
except Exception as e:
    print(f"[ERROR] Error loading MRI model: {e}")
    mri_model = None

try:
    ct_model = tf.keras.models.load_model(CT_MODEL_PATH)
    print("[OK] CT model loaded successfully")
except Exception as e:
    print(f"[ERROR] Error loading CT model: {e}")
    ct_model = None

def preprocess(img):
    """Preprocess image for model prediction"""
    img = img.resize((224, 224))
    img_array = np.array(img)
    
    # Convert to RGB if grayscale
    if len(img_array.shape) == 2:
        img_array = np.stack([img_array] * 3, axis=-1)
    elif img_array.shape[2] == 4:  # RGBA
        img_array = img_array[:, :, :3]
    
    # Normalize
    img_array = img_array / 255.0
    return np.expand_dims(img_array, axis=0)

def image_to_base64(img_array):
    """Convert numpy array to base64 string for HTML display"""
    # Ensure uint8
    if img_array.dtype != np.uint8:
        img_array = np.uint8(np.clip(img_array, 0, 1) * 255)
    
    # Convert to PIL Image
    img = Image.fromarray(img_array)
    
    # Save to buffer
    buffer = BytesIO()
    img.save(buffer, format="PNG")
    buffer.seek(0)
    
    # Encode to base64
    img_base64 = base64.b64encode(buffer.read()).decode()
    return f"data:image/png;base64,{img_base64}"

@app.route("/", methods=["GET", "POST"])
def index():
    report = ""
    original_img_base64 = ""
    gradcam_img_base64 = ""
    
    if request.method == "POST":
        try:
            scan_type = request.form["scan"]
            image = Image.open(request.files["image"])
            
            # Convert to RGB if needed
            if image.mode != 'RGB':
                image = image.convert('RGB')

            # Preprocess image
            img = preprocess(image)
            
            # Convert original image to base64 for display
            original_resized = image.resize((224, 224))
            original_img_base64 = image_to_base64(np.array(original_resized))

            # Make prediction based on scan type
            model = None
            last_conv_layer = None
            
            if scan_type == "xray":
                if xray_model is None:
                    raise Exception("X-Ray model not loaded. Please place fracture_model_resnet50.h5 in models/ folder")
                model = xray_model
                pred = xray_model.predict(img, verbose=0)[0][0]
                label = "Fracture Detected" if pred > 0.5 else "No Fracture"
                last_conv_layer = last_conv_layer = get_last_conv_layer_name(model) # ResNet50's last conv layer
                
            elif scan_type == "mri":
                if mri_model is None:
                    raise Exception("MRI model not loaded. Please place best_mri_model.h5 in models/ folder")
                model = mri_model
                pred = mri_model.predict(img, verbose=0)[0][0]
                label = "Brain Cancer Detected" if pred > 0.5 else "Normal Brain"
                last_conv_layer = get_last_conv_layer_name(model)
                
            else:  # ct scan
                if ct_model is None:
                    raise Exception("CT model not loaded. Please place ct_scan_final_best.h5 in models/ folder")
                model = ct_model
                pred = ct_model.predict(img, verbose=0)[0][0]
                label = "Chest Cancer Detected" if pred > 0.5 else "Normal Chest"
                last_conv_layer = get_last_conv_layer_name(model)

            # Calculate confidence
            confidence = round(float(pred * 100), 2) if pred > 0.5 else round(float((1 - pred) * 100), 2)

            # Generate GradCAM visualization
            try:
                if last_conv_layer:
                    heatmap = make_gradcam_heatmap(img, model, last_conv_layer)
                    gradcam_img = create_gradcam_image(original_resized, heatmap)
                    gradcam_img_base64 = image_to_base64(gradcam_img)
                else:
                    print("Could not find convolutional layer for GradCAM")
            except Exception as e:
                print(f"Error generating GradCAM: {e}")
                # Continue without GradCAM

            # Generate AI-powered medical report using Gemini
            report = generate_medical_report(
                scan_type.upper(),
                label,
                confidence
            )

        except Exception as e:
            report = f"<div class='error'>⚠️ Analysis Error: {str(e)}</div>"
            print(f"Error during analysis: {e}")

    return render_template("index.html", 
                         report=report, 
                         original_img=original_img_base64,
                         gradcam_img=gradcam_img_base64)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)