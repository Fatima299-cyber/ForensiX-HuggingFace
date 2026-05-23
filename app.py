import gradio as gr
import tensorflow as tf
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ExifTags
import os
import io
import base64
from datetime import datetime
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import letter
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from huggingface_hub import hf_hub_download
import cv2
from collections import deque


# Suppress TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

print("=" * 50)
print("🔍 FORENSIXX - Image Forgery Detection System")
print("=" * 50)

# Download models from your model repository
print("\n📥 Downloading models from FatimaAkhtar2005/forensix-models...")

cnn_model = None
unet_model = None

try:
    # Download CNN model
    cnn_model_path = hf_hub_download(
        repo_id="FatimaAkhtar2005/forensix-models",
        filename="cnn_model.h5",
        cache_dir="./models_cache",
        revision="master"
    )

    print(f"✅ CNN model downloaded: {cnn_model_path}")

    # Load CNN model
    cnn_model = tf.keras.models.load_model(
        cnn_model_path,
        compile=False
    )

    print("✅ CNN model loaded successfully")

except Exception as e:
    print(f"❌ CNN model error: {e}")

try:
    # Download U-Net model
    unet_model_path = hf_hub_download(
        repo_id="FatimaAkhtar2005/forensix-models",
        filename="unet_model.h5",
        cache_dir="./models_cache",
        revision="master"
    )

    print(f"✅ U-Net model downloaded: {unet_model_path}")

    # Load U-Net model
    unet_model = tf.keras.models.load_model(
        unet_model_path,
        compile=False
    )

    print("✅ U-Net model loaded successfully")

except Exception as e:
    print(f"❌ U-Net model error: {e}")
print("\n" + "=" * 50)
# Store last 20 analyses
analysis_history = deque(maxlen=20)

def preprocess_image(image, target_size=(128, 128)):
    """Generate ELA-based grayscale input for CNN"""

    # Generate ELA image
    ela_image = generate_ela_image(image)

    # Convert to grayscale
    ela_image = ela_image.convert("L")

    # Resize
    ela_image = ela_image.resize(target_size)

    # Normalize
    img_array = np.array(ela_image).astype("float32") / 255.0

    # Add channel dimension -> (128,128,1)
    img_array = np.expand_dims(img_array, axis=-1)

    # Add batch dimension -> (1,128,128,1)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


def generate_ela_image(image_path, quality=90):
    """Generate Error Level Analysis image"""
    if isinstance(image_path, str):
        img = Image.open(image_path)
    else:
        img = image_path
    
    # Save and re-save at different quality
    temp_path = "/tmp/temp_ela.jpg"
    img.save(temp_path, 'JPEG', quality=quality)
    ela_img = Image.open(temp_path)
    
    # Calculate difference
    ela_array = np.array(img) - np.array(ela_img)
    ela_array = np.abs(ela_array) * 10  # Amplify differences
    ela_array = np.clip(ela_array, 0, 255).astype(np.uint8)
    
    return Image.fromarray(ela_array)

def extract_metadata(image):
    """Extract image metadata safely"""

    try:

        metadata_text = ""

        # Basic info
        metadata_text += f"Format: {image.format}\n"
        metadata_text += f"Mode: {image.mode}\n"
        metadata_text += f"Size: {image.size[0]} x {image.size[1]}\n"

        # EXIF data
        exif_data = image.getexif()

        if exif_data:

            metadata_text += "\nEXIF Metadata:\n"

            for tag_id, value in exif_data.items():

                tag = ExifTags.TAGS.get(tag_id, tag_id)

                metadata_text += f"{tag}: {value}\n"

        else:

            metadata_text += "\nNo EXIF metadata found."

        return metadata_text

    except Exception as e:

        return f"Metadata extraction error: {str(e)}"

def create_confusion_matrix(results):
    """Create confusion matrix visualization (simplified for demo)"""
    fig, ax = plt.subplots(figsize=(6, 5))
    # Sample data - replace with actual metrics
    matrix = np.array([[85, 15], [10, 90]])
    ax.matshow(matrix, cmap='Blues', alpha=0.8)
    
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(matrix[i, j]), ha='center', va='center')
    
    ax.set_xticklabels(['', 'Authentic', 'Forged'])
    ax.set_yticklabels(['', 'Authentic', 'Forged'])
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')
    ax.set_title('Confusion Matrix')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    return buf

def generate_pdf_report(original_image, result_text, confidence, mask_image, ela_image):
    """Generate PDF report with all results"""
    pdf_buffer = io.BytesIO()
    c = canvas.Canvas(pdf_buffer, pagesize=letter)
    width, height = letter
    
    # Title
    c.setFont("Helvetica-Bold", 24)
    c.drawString(50, height - 50, "ForensiX - Forgery Detection Report")
    
    # Date
    c.setFont("Helvetica", 12)
    c.drawString(50, height - 80, f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Results
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, height - 120, "Detection Results:")
    c.setFont("Helvetica", 14)
    c.drawString(70, height - 145, f"Verdict: {result_text}")
    c.drawString(70, height - 170, f"Confidence: {confidence:.1%}")
    
    # Save images temporarily
    temp_images = []
    
    # Original image
    if original_image:
        orig_path = "/tmp/original.png"
        if isinstance(original_image, np.ndarray):
            Image.fromarray(original_image.astype('uint8')).save(orig_path)
        else:
            original_image.save(orig_path)
        c.drawString(50, height - 210, "Original Image:")
        c.drawImage(orig_path, 50, height - 400, width=200, height=150)
        temp_images.append(orig_path)
    
    # Mask image
    if mask_image is not None:
        mask_path = "/tmp/mask.png"
        if isinstance(mask_image, np.ndarray):
            Image.fromarray(mask_image.astype('uint8')).save(mask_path)
        else:
            mask_image.save(mask_path)
        c.drawString(280, height - 210, "Tamper Localization:")
        c.drawImage(mask_path, 280, height - 400, width=200, height=150)
        temp_images.append(mask_path)
    
    # ELA image
    if ela_image:
        ela_path = "/tmp/ela.png"
        if isinstance(ela_image, np.ndarray):
            Image.fromarray(ela_image.astype('uint8')).save(ela_path)
        else:
            ela_image.save(ela_path)
        c.drawString(50, height - 430, "Error Level Analysis:")
        c.drawImage(ela_path, 50, height - 600, width=200, height=150)
        temp_images.append(ela_path)
    
    c.save()
    pdf_buffer.seek(0)

    # Save PDF as actual file
    pdf_path = "/tmp/forensix_report.pdf"

    with open(pdf_path, "wb") as f:
        f.write(pdf_buffer.getvalue())

    # Cleanup
    for temp in temp_images:
        try:
            os.remove(temp)
        except:
            pass

    return pdf_path

def detect_forgery(image):
    """Main prediction function with all features"""
    if image is None:
        return "No image uploaded", None, None, None, None
    
    try:
        # Preprocess
        input_data = preprocess_image(image)
        
        # CNN Prediction
        if cnn_model is not None:
            cnn_pred = cnn_model.predict(input_data, verbose=0)
            confidence = float(cnn_pred[0][0]) if cnn_pred[0][0] > 0.5 else 1 - float(cnn_pred[0][0])
            is_forged = cnn_pred[0][0] > 0.5
            verdict = "🔴 FORGED" if is_forged else "🟢 AUTHENTIC"
            result_text = f"{verdict}\nConfidence: {confidence:.1%}"
        else:
            result_text = "⚠️ Model not loaded"
            confidence = 0.0
            is_forged = False
        
        # U-Net Mask
        mask_overlay = None

        if unet_model is not None:

            # Generate ELA image for U-Net
            ela_image_unet = generate_ela_image(image)

            # Convert to grayscale
            ela_image_unet = ela_image_unet.convert("L")

            # Resize to U-Net expected input size
            ela_image_unet = ela_image_unet.resize((128, 128))

            # Normalize
            unet_input = np.array(ela_image_unet).astype("float32") / 255.0

            # Add channel dimension
            unet_input = np.expand_dims(unet_input, axis=-1)

            # Add batch dimension
            unet_input = np.expand_dims(unet_input, axis=0)

            # Predict forgery mask
            mask = unet_model.predict(unet_input, verbose=0)

            mask = (mask[0, :, :, 0] * 255).astype(np.uint8)

            # Create overlay
            original = np.array(image.resize((128, 128)))

            mask_colored = np.zeros_like(original)

            mask_colored[:, :, 0] = mask

            mask_overlay = cv2.addWeighted(
                original,
                0.7,
                mask_colored,
                0.3,
                0
            )
        
        # Generate ELA image
        ela_image = generate_ela_image(image)
        # Extract metadata
        metadata_text = extract_metadata(image)
        
        # Generate PDF report
        pdf_report = generate_pdf_report(image, verdict if 'verdict' in locals() else "Unknown", 
                                        confidence, mask_overlay, ela_image)
        
        # Generate confusion matrix (for metrics display)
        if cnn_model is not None:
            conf_matrix_buf = create_confusion_matrix(None)
            conf_matrix_buf.seek(0)
            conf_matrix = Image.open(conf_matrix_buf)
        else:
            conf_matrix = None
        
        # Save history
        history_entry = f"{datetime.now().strftime('%H:%M:%S')} | {verdict} | {confidence:.1%}"
        analysis_history.appendleft(history_entry)

        # Convert history to text
        history_text = "\n".join(analysis_history)

        return (result_text,mask_overlay,ela_image,pdf_report,conf_matrix,metadata_text,history_text)
        
    except Exception as e:
        error_msg = f"Error: {str(e)}"
        return error_msg, None, None, None, None, "No metadata available", ""

# Create Gradio interface
with gr.Blocks(title="ForensiX - Image Forgery Detection",theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🔍 ForensiX: Advanced Image Forgery Detection System
    Developed by Fatima Akhtar • Final Year Project • AI Image Forensics
    ### Upload an image to detect manipulation and forgery
    Detect:
    - Copy-Move Forgery
    - Splicing Manipulation
    - Image Tampering
    ### Features
    ✅ CNN Classification  
    ✅ U-Net Localization  
    ✅ Error Level Analysis (ELA)  
    ✅ Metadata Extraction  
    ✅ PDF Report Generation
    """)
    input_image = gr.Image(
        label="📤 Upload Image",
        type="pil"
    )

    submit_btn = gr.Button(
    "🔍 Detect Forgery",
    variant="primary",
    size="lg"
    )
    result_output = gr.Textbox(
        label="🧠 Detection Result",
        lines=3
    )

    # Side-by-side section
    with gr.Row():

        with gr.Column():
            mask_output = gr.Image(
                label="🔴 Tamper Localization (Red = Manipulated)",
                type="numpy"
            )

        with gr.Column():
            ela_output = gr.Image(
                label="📊 Error Level Analysis (ELA)",
                type="pil"
            )
    # Side-by-side section
    with gr.Row():
        with gr.Column():

            matrix_output = gr.Image(
                label="📈 Model Performance Metrics",
                type="pil"
            )
        with gr.Column():
            metadata_output = gr.Textbox(
            label="🧾 Image Metadata",
            lines=12
            )
    history_output = gr.Textbox(
    label="🕘 Recent Analysis History",
    lines=8
    )
    pdf_output = gr.File(
        label="📄 Download PDF Report"
    )
    
    submit_btn.click(
        fn=detect_forgery,
        inputs=input_image,
        outputs=[result_output, mask_output, ela_output, pdf_output, matrix_output, metadata_output,history_output]
    )
    
    gr.Markdown("""
    ---
    ### How to Interpret Results:
    - **FORGED** ❌: Image shows signs of manipulation
    - **AUTHENTIC** ✅: No manipulation detected
    - **Confidence Score**: Percentage of certainty
    - **Red Areas**: Suspected tampered regions
    - **ELA**: Bright areas indicate potential editing
    
    **Models loaded from:** FatimaAkhtar2005/forensix-models
    """)

# Launch the app
if __name__ == "__main__":
    demo.launch(
        auth=[
            ("fatima", "1234"),
            ("supervisor", "fyp2026")
        ],
    server_name="0.0.0.0",
    server_port=7860,
    share=True
)