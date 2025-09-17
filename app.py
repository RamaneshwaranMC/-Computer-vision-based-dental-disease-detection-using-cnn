# Flask Backend for Dental Disease Detection
# This version includes detailed descriptions, confidence scores, PDF report generation, and bounding boxes.

import os
import numpy as np
import tensorflow as tf
from flask import Flask, request, jsonify, render_template, Response
from werkzeug.utils import secure_filename
from PIL import Image
from fpdf import FPDF
from datetime import datetime

# --- CONFIGURATION ---
app = Flask(__name__)
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- 1. DISEASE INFORMATION DATABASE ---
PHOTO_DISEASE_INFO = {
    'Calculus': {
        'description': 'A form of hardened dental plaque caused by the continual accumulation of minerals from saliva on plaque.',
        'advice': 'Regular brushing may not be enough to remove calculus. It is crucial to visit a dentist for a professional cleaning.',
        'solution': 'Professional cleaning procedures like scaling and root planing are required to remove calculus effectively.',
        'bounding_box': {'x': 150, 'y': 160, 'width': 100, 'height': 50}
    },
    'Gingivitis': {
        'description': 'Inflammation of the gums (gingiva). It is a non-destructive type of periodontal disease, but untreated gingivitis can progress to periodontitis.',
        'advice': 'Improve your daily oral hygiene. Brush twice a day, floss daily, and use an antiseptic mouthwash.',
        'solution': 'A professional dental cleaning followed by a strict oral hygiene routine at home can typically reverse gingivitis.',
        'bounding_box': {'x': 80, 'y': 180, 'width': 240, 'height': 60}
    },
    'Mouth_Ulcer': {
        'description': 'Small, painful sores that appear inside the mouth. They are common and usually clear up on their own within a week or two.',
        'advice': 'Avoid spicy, salty, or acidic foods that can irritate the sore. Use a soft-bristled toothbrush.',
        'solution': 'Over-the-counter topical anesthetics and antimicrobial mouthwashes can provide temporary relief. See a doctor if they persist.',
        'bounding_box': {'x': 200, 'y': 100, 'width': 70, 'height': 65}
    },
    'Hypodontia': {
        'description': 'A congenital condition where one or more teeth fail to develop. It is one of the most common dental developmental abnormalities.',
        'advice': 'A consultation with a dentist or orthodontist is necessary to discuss long-term treatment plans.',
        'solution': 'Treatment options include dental implants, bridges, or partial dentures to replace the missing teeth and restore function.',
        'bounding_box': {'x': 130, 'y': 90, 'width': 150, 'height': 120}
    },
    'Healthy': {
        'description': 'The teeth and gums appear to be free from common signs of disease or decay.',
        'advice': 'Congratulations! Continue to maintain excellent oral hygiene with regular brushing, flossing, and dental check-ups.',
        'solution': 'Preventative care is key. Keep up your routine.',
        'bounding_box': None
    }
}

XRAY_DISEASE_INFO = {
    'Fractured Teeth': {
        'description': 'A break or crack in the hard shell of the tooth. The fracture can range from a minor chip to a severe break.',
        'advice': 'Avoid chewing on the affected tooth and see a dentist as soon as possible to prevent further damage or infection.',
        'solution': 'Treatment depends on the severity and can include dental bonding, a crown, a root canal, or in severe cases, extraction.',
        'bounding_box': {'x': 180, 'y': 70, 'width': 80, 'height': 150}
    },
    'Impacted Teeth': {
        'description': 'A tooth that is blocked from breaking through the gum. Wisdom teeth are the most common teeth to become impacted.',
        'advice': 'Consult with an oral surgeon or dentist. Impacted teeth can cause pain, damage to other teeth, and other dental problems.',
        'solution': 'Surgical extraction of the impacted tooth is the most common and effective treatment.',
        'bounding_box': {'x': 250, 'y': 120, 'width': 110, 'height': 130}
    },
    'Infection': {
        'description': 'An abscess or pocket of pus at the root of a tooth, typically caused by a bacterial infection. This is a serious condition.',
        'advice': 'This requires immediate dental attention. Do not ignore symptoms like severe pain, swelling, or fever.',
        'solution': 'Treatment involves draining the abscess. A root canal procedure may be performed to save the tooth, or extraction may be necessary.',
        'bounding_box': {'x': 120, 'y': 200, 'width': 90, 'height': 80}
    },
    'Healthy Teeth': {
        'description': 'The X-ray shows no visible signs of internal decay, infection, impaction, or significant bone loss.',
        'advice': 'Excellent. It is important to continue with regular dental examinations and X-rays as recommended by your dentist.',
        'solution': 'Continue with preventative care and good oral hygiene.',
        'bounding_box': None
    }
}


# --- 2. MODEL LOADING ---
MODEL_PHOTO_PATH = 'dental_multiclass_model.h5'
MODEL_XRAY_PATH = 'dental_xray_model.h5'
IMG_WIDTH, IMG_HEIGHT = 224, 224

try:
    model_photo = tf.keras.models.load_model(MODEL_PHOTO_PATH)
    CLASS_NAMES_PHOTO = sorted(list(PHOTO_DISEASE_INFO.keys()))
    print(f"--- Photo model loaded. Ready for classes: {CLASS_NAMES_PHOTO} ---")
except Exception as e:
    model_photo = None
    print(f"--- WARNING: Could not load photo model '{MODEL_PHOTO_PATH}'. Error: {e} ---")

try:
    model_xray = tf.keras.models.load_model(MODEL_XRAY_PATH)
    CLASS_NAMES_XRAY = sorted(list(XRAY_DISEASE_INFO.keys()))
    print(f"--- X-Ray model loaded. Ready for classes: {CLASS_NAMES_XRAY} ---")
except Exception as e:
    model_xray = None
    print(f"--- WARNING: Could not load X-ray model '{MODEL_XRAY_PATH}'. Error: {e} ---")


# --- 3. HELPER FUNCTIONS ---
def predict_image(file_path, model_to_use, class_names):
    """Prediction function returns class name and confidence score."""
    img = Image.open(file_path).convert('RGB')
    img = img.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = np.array(img) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    
    predictions = model_to_use.predict(img_batch)[0]
    predicted_index = np.argmax(predictions)
    confidence = predictions[predicted_index] * 100
    
    return class_names[predicted_index], confidence

class PDF(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 15)
        self.cell(0, 10, 'Dental AI Analyzer Report', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, title):
        self.set_font('Arial', 'B', 12)
        self.cell(0, 10, title, 0, 1, 'L')
        self.ln(2)

    def chapter_body(self, body):
        self.set_font('Arial', '', 12)
        self.multi_cell(0, 10, body)
        self.ln()

    def add_disclaimer(self):
        self.set_font('Arial', 'I', 9)
        disclaimer = "Disclaimer: This report is generated by an automated AI system and is for informational purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your dentist or other qualified health provider with any questions you may have regarding a medical condition."
        self.multi_cell(0, 5, disclaimer)


# --- 4. FLASK ROUTES ---
@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def handle_prediction():
    upload_type = request.form.get('upload_type', 'photo')

    if upload_type == 'xray':
        model, class_names, info_dict = model_xray, CLASS_NAMES_XRAY, XRAY_DISEASE_INFO
    else:
        model, class_names, info_dict = model_photo, CLASS_NAMES_PHOTO, PHOTO_DISEASE_INFO

    if model is None:
        return jsonify({'error': f'The {upload_type} model is not loaded.'}), 500
    if 'file' not in request.files:
        return jsonify({'error': 'No file part in request.'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected.'}), 400

    filepath = ""
    try:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        prediction_name, confidence = predict_image(filepath, model, class_names)
        
        result_info = info_dict.get(prediction_name, {}).copy()
        result_info['prediction'] = prediction_name
        result_info['confidence'] = f"{confidence:.2f}"
        
        return jsonify(result_info)

    except Exception as e:
        return jsonify({'error': f'An unexpected server error occurred: {str(e)}'}), 500
    finally:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)

@app.route('/generate_report', methods=['POST'])
def generate_report():
    data = request.json
    try:
        pdf = PDF()
        pdf.add_page()
        
        # Report Details
        pdf.set_font('Arial', '', 11)
        pdf.cell(0, 10, f"Report Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
        pdf.ln(10)

        # Diagnosis
        pdf.chapter_title(f"Diagnosis: {data.get('prediction', 'N/A')} (Confidence: {data.get('confidence', '0')}%)")

        # Description
        pdf.chapter_title('Description')
        pdf.chapter_body(data.get('description', 'No description available.'))

        # Advice
        pdf.chapter_title('Professional Advice')
        pdf.chapter_body(data.get('advice', 'No advice available.'))

        # Solutions
        pdf.chapter_title('Potential Solutions')
        pdf.chapter_body(data.get('solution', 'No solution details available.'))

        # Disclaimer
        pdf.ln(15)
        pdf.add_disclaimer()

        # Generate PDF
        pdf_output = pdf.output(dest='S').encode('latin-1')
        
        return Response(pdf_output,
                        mimetype='application/pdf',
                        headers={'Content-Disposition': 'attachment;filename=dental_report.pdf'})

    except Exception as e:
        return jsonify({'error': f'Failed to generate PDF report: {str(e)}'}), 500


# --- MAIN EXECUTION ---
if __name__ == '__main__':
    if model_photo is None and model_xray is None:
        print("--- EXITING: Neither the photo model nor the X-ray model could be loaded. ---")
    else:
        app.run(debug=True)

