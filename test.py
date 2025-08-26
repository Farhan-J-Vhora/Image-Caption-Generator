from flask import Flask, request, jsonify, render_template
import os
import base64
from io import BytesIO
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
import torch
from PIL import Image
import uuid

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Global variables to store model
model = None
feature_extractor = None
tokenizer = None
device = None


def load_model():
    """Load model and processor once"""
    global model, feature_extractor, tokenizer, device

    print("Loading model...")
    model = VisionEncoderDecoderModel.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning")
    feature_extractor = ViTImageProcessor.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning")
    tokenizer = AutoTokenizer.from_pretrained(
        "nlpconnect/vit-gpt2-image-captioning")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    print(f"Model loaded on device: {device}")


# Caption generation settings
max_length = 16
num_beams = 4
gen_kwargs = {"max_length": max_length, "num_beams": num_beams}


def predict_step(images):
    """Generate captions for images"""
    pixel_values = feature_extractor(
        images=images, return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    output_ids = model.generate(pixel_values, **gen_kwargs)
    preds = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    preds = [pred.strip() for pred in preds]
    return preds


@app.route('/')
def index():
    """Render main page"""
    return render_template('index.html')


@app.route('/generate_caption', methods=['POST'])
def generate_caption():
    """Generate caption for uploaded image"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400

        # Check if file is an image
        if not file.content_type.startswith('image/'):
            return jsonify({'error': 'File must be an image'}), 400

        # Open and process image
        image = Image.open(file.stream)
        if image.mode != "RGB":
            image = image.convert("RGB")

        # Generate caption
        captions = predict_step([image])

        # Convert image to base64 for display
        buffered = BytesIO()
        # Resize image for display (max 500px width/height)
        image.thumbnail((500, 500), Image.Resampling.LANCZOS)
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            'success': True,
            'caption': captions[0],
            'image': f'data:image/png;base64,{img_str}'
        })

    except Exception as e:
        print(f"Error generating caption: {str(e)}")
        return jsonify({'error': f'Failed to generate caption: {str(e)}'}), 500


@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device) if device else None
    })


if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)

    # Load model on startup
    load_model()

    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
