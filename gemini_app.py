import streamlit as st
import google.generativeai as genai
from PIL import Image
import os
import base64
from io import BytesIO

# Configure page
st.set_page_config(
    page_title="Gemini Vision Caption Generator",
    page_icon="🌟",
    layout="wide"
)


@st.cache_resource
def setup_gemini():
    """Initialize Gemini API"""
    api_key = None

    # Try to get API key from different sources
    if "GOOGLE_API_KEY" in os.environ:
        api_key = os.environ["GOOGLE_API_KEY"]
    else:
        # Safely check for secrets
        try:
            if "GOOGLE_API_KEY" in st.secrets:
                api_key = st.secrets["GOOGLE_API_KEY"]
        except:
            pass  # No secrets file exists, that's fine

    if api_key:
        genai.configure(api_key=api_key)
        return True
    return False


def get_gemini_models():
    """Get available Gemini models"""
    try:
        models = genai.list_models()
        vision_models = []
        for model in models:
            if 'vision' in model.name.lower() or 'pro' in model.name.lower():
                vision_models.append(model.name)
        return vision_models if vision_models else ['gemini-1.5-flash', 'gemini-1.5-pro']
    except:
        # Fallback to known models - Flash first (better rate limits)
        return ['gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-pro-vision']


def generate_caption_with_gemini(image, model_name, prompt_style, custom_prompt=None):
    """Generate caption using Gemini Vision"""

    # Prompt templates
    prompts = {
        "simple": "Describe this image in one clear, concise sentence.",
        "detailed": "Provide a detailed description of this image, including objects, people, setting, colors, and activities.",
        "creative": "Write a creative and engaging description of this image that captures its mood and story.",
        "technical": "Analyze this image from a technical perspective, describing composition, lighting, colors, and visual elements.",
        "accessibility": "Write an accessibility-friendly description of this image for visually impaired users.",
        "social_media": "Write a catchy social media caption for this image.",
        "custom": custom_prompt or "Describe this image."
    }

    try:
        # Initialize the model
        model = genai.GenerativeModel(model_name)

        # Generate caption
        response = model.generate_content([
            prompts[prompt_style],
            image
        ])

        return response.text.strip()

    except Exception as e:
        error_msg = str(e)
        if "429" in error_msg:
            return "Rate limit exceeded! Try: 1) Switch to 'gemini-1.5-flash' model, 2) Wait a few minutes, or 3) Use free local models instead."
        elif "quota" in error_msg.lower():
            return "Daily quota exceeded! Try: 1) Wait until tomorrow, 2) Switch to 'gemini-1.5-flash', or 3) Use completely free local models."
        else:
            return f"Error: {error_msg}"


# Main UI
st.title("🌟 Gemini Vision Image Caption Generator")
st.write("Use Google's powerful Gemini AI to generate intelligent image captions!")

# Sidebar configuration
st.sidebar.title("⚙️ Configuration")

# API Key setup
api_key_available = setup_gemini()

if not api_key_available:
    st.sidebar.warning("⚠️ Google API Key Required")
    api_key_input = st.sidebar.text_input(
        "Enter your Google API Key:",
        type="password",
        help="Get your free API key from https://makersuite.google.com/app/apikey"
    )

    if api_key_input:
        genai.configure(api_key=api_key_input)
        api_key_available = True
        st.sidebar.success("✅ API Key configured!")
    else:
        st.sidebar.info("""
        **Get Your Free API Key:**
        1. Visit https://makersuite.google.com/app/apikey
        2. Sign in with Google account
        3. Create new API key
        4. Paste it above
        
        **Free Tier Includes:**
        - 15 requests per minute
        - 1,500 requests per day
        - No credit card required
        """)

# Model selection with hardcoded options
available_models = [
    "gemini-1.5-flash",     # Best for free tier
    "gemini-1.5-pro",       # Higher quality but strict limits
    "gemini-pro-vision"     # Older model
]

if api_key_available:
    selected_model = st.sidebar.selectbox(
        "Choose Gemini Model:",
        available_models,
        index=0,  # Flash is default (best rate limits)
        help="🔥 Flash: Best rate limits (15/min, 1500/day)\n💎 Pro: Higher quality but strict limits (2/min, 50/day)"
    )

    # Rate limit info
    if "flash" in selected_model.lower():
        st.sidebar.success("✅ Flash: 15 requests/min, 1,500/day")
    elif "1.5-pro" in selected_model.lower():
        st.sidebar.warning("⚠️ Pro: Only 2 requests/min, 50/day")
    else:
        st.sidebar.info("ℹ️ Legacy model with moderate limits")
else:
    selected_model = "gemini-1.5-flash"

# Caption style selection
caption_styles = {
    "Simple": "simple",
    "Detailed": "detailed",
    "Creative": "creative",
    "Technical": "technical",
    "Accessibility": "accessibility",
    "Social Media": "social_media",
    "Custom Prompt": "custom"
}

selected_style = st.sidebar.selectbox(
    "Caption Style:",
    list(caption_styles.keys()),
    index=1,
    help="Choose the type of caption you want"
)

# Custom prompt input
custom_prompt = None
if selected_style == "Custom Prompt":
    custom_prompt = st.sidebar.text_area(
        "Custom Prompt:",
        placeholder="Enter your custom prompt for describing the image...",
        height=100
    )

# Model info
with st.sidebar.expander("🤖 Model Info"):
    if "flash" in selected_model.lower():
        st.write("""
        **Gemini 1.5 Flash:**
        - ⚡ Fast responses
        - 💰 Lower cost
        - 🎯 Good quality
        - 🆓 Free tier available
        """)
    elif "pro" in selected_model.lower():
        st.write("""
        **Gemini 1.5 Pro:**
        - 🧠 Highest quality
        - 🔍 More detailed analysis
        - 💡 Better reasoning
        - 🆓 Free tier available
        """)

# File uploader
uploaded_file = st.file_uploader(
    "📁 Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp", "gif"],
    help="Supported formats: JPG, PNG, WebP, BMP, GIF"
)

if uploaded_file is not None:
    # Create two columns
    col1, col2 = st.columns([1, 1])

    with col1:
        # Load and display image
        image = Image.open(uploaded_file)
        if image.mode != "RGB":
            image = image.convert("RGB")

        st.image(image, caption="Uploaded Image", use_container_width=True)

        # Image info
        st.write("**Image Details:**")
        st.write(f"- Size: {image.size[0]} x {image.size[1]} pixels")
        st.write(f"- Format: {uploaded_file.type}")
        st.write(f"- File size: {len(uploaded_file.getvalue()) / 1024:.1f} KB")

    with col2:
        # Generate caption
        if st.button("🚀 Generate Caption", type="primary", disabled=not api_key_available):
            if not api_key_available:
                st.error("Please provide a Google API key to generate captions.")
            else:
                with st.spinner(f"Gemini {selected_model.split('-')[-1].upper()} is analyzing your image..."):
                    caption = generate_caption_with_gemini(
                        image,
                        selected_model,
                        caption_styles[selected_style],
                        custom_prompt
                    )

                    if not caption.startswith("Error"):
                        st.success("**🎉 Caption Generated!**")
                        st.markdown(f"### 📝 Caption:")
                        st.markdown(f'*"{caption}"*')

                        # Copy-friendly text area
                        st.text_area(
                            "Copy-friendly caption:",
                            value=caption,
                            height=100,
                            key="caption_copy"
                        )

                        # Quick actions
                        st.markdown("**Quick Actions:**")
                        col_a, col_b = st.columns(2)
                        with col_a:
                            if st.button("📋 Copy to Clipboard"):
                                st.write("Caption ready to copy above! ☝️")
                        with col_b:
                            if st.button("🔄 Try Different Style"):
                                st.info(
                                    "Change the caption style in the sidebar and click generate again!")
                    else:
                        st.error(f"Failed to generate caption: {caption}")
                        st.info(
                            "Try again or check your API key and internet connection.")

# Comparison with other services
with st.expander("🔍 Why Choose Gemini?"):
    st.write("""
    | Feature | Gemini | GPT-4V | BLIP (Free) |
    |---------|--------|--------|-------------|
    | **Cost** | 🆓 Free tier + Paid | 💰 Paid only | 🆓 Completely free |
    | **Quality** | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐⭐⭐ Excellent | ⭐⭐⭐ Good |
    | **Speed** | ⚡ Very fast | ⚡ Fast | 🐌 Slower |
    | **Free Limit** | 1,500/day | None | Unlimited |
    | **Setup** | 🔑 API key | 🔑 API key | 📦 Local install |
    | **Context** | 🧠 Excellent | 🧠 Excellent | 🤖 Basic |
    
    **Gemini Advantages:**
    - 🆓 Generous free tier (1,500 requests/day)
    - 🚀 Very fast response times  
    - 🎯 Excellent caption quality
    - 🌐 No local installation needed
    - 🔒 Privacy-conscious (Google's AI principles)
    """)

# Getting started guide
with st.expander("🚀 Getting Started"):
    st.write("""
    **Step 1: Get Your Free API Key**
    1. Visit [Google AI Studio](https://makersuite.google.com/app/apikey)
    2. Sign in with your Google account
    3. Click "Create API Key"
    4. Copy the key and paste it in the sidebar
    
    **Step 2: Upload and Caption**
    1. Upload any image (JPG, PNG, WebP, etc.)
    2. Choose your preferred caption style
    3. Click "Generate Caption"
    4. Copy and use your caption!
    
    **Free Tier Limits:**
    - ✅ 15 requests per minute
    - ✅ 1,500 requests per day
    - ✅ No credit card required
    - ✅ No usage expires
    """)

# Installation for local use
with st.expander("💻 Run Locally"):
    st.code("""
# Install required packages
pip install streamlit google-generativeai pillow

# Set environment variable (optional)
export GOOGLE_API_KEY="your-api-key-here"

# Run the app
streamlit run app.py
    """, language="bash")

if not uploaded_file:
    st.info("👆 Upload an image above to start generating captions with Gemini!")

    # Example images section
    st.markdown("### 🖼️ Try These Examples:")
    st.write("Don't have an image handy? Try uploading photos of:")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.write("🏞️ **Landscapes**\n- Nature scenes\n- City views\n- Sunsets")
    with col2:
        st.write("👥 **People & Pets**\n- Family photos\n- Pet pictures\n- Activities")
    with col3:
        st.write("🍕 **Objects**\n- Food items\n- Artwork\n- Products")

# Footer
st.markdown("---")
st.markdown("""
**🌟 Powered by Google Gemini Vision AI**

*This app uses Google's Gemini AI to generate intelligent, context-aware image captions. 
Perfect for accessibility, social media, content creation, and more!*
""")
