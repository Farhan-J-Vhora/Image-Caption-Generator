from flask import Flask, request, jsonify, render_template
import os
import base64
from io import BytesIO
from PIL import Image
import google.generativeai as genai

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Replace with your actual API key
GEMINI_API_KEY = "AIzaSyDbVpzux2pwMmtJ6BREjn9hCjJY_8uFpUk"

# Global variables
model = None


def load_model():
    """Initialize Gemini model"""
    global model

    print("Initializing Gemini model...")
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash')
    print("Gemini model initialized successfully")


def generate_caption(image):
    """Generate caption for image using Gemini"""
    try:
        prompt = "Write caption for this image in one sentence like the decribing the image. Keep it concise and descriptive."
        response = model.generate_content([prompt, image])
        return response.text.strip()
    except Exception as e:
        print(f"Error generating caption: {str(e)}")
        raise


@app.route('/')
def index():
    """Render main page"""
    return render_template('gemini_index.html')


@app.route('/generate_caption', methods=['POST'])
def generate_caption_endpoint():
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

        # Generate caption using Gemini
        caption = generate_caption(image)

        # Convert image to base64 for display
        buffered = BytesIO()
        # Resize image for display (max 500px width/height)
        image.thumbnail((500, 500), Image.Resampling.LANCZOS)
        image.save(buffered, format="PNG")
        img_str = base64.b64encode(buffered.getvalue()).decode()

        return jsonify({
            'success': True,
            'caption': caption,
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
        'api_key_configured': bool(GEMINI_API_KEY and GEMINI_API_KEY != "YOUR_API_KEY_HERE")
    })


if __name__ == '__main__':
    # Create templates directory if it doesn't exist
    os.makedirs('templates', exist_ok=True)
    os.makedirs('static', exist_ok=True)

    # Load model on startup
    load_model()

    # Run Flask app
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
