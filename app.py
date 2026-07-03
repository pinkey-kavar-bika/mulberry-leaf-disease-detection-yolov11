"""
Gradio Web Interface for Mulberry Leaf Detection & Classification

A beautiful, user-friendly interface for:
1. Detecting mulberry leaves
2. Classifying health status (healthy/unhealthy)

Run: python app.py
"""

import sys
import io
import os
from pathlib import Path
import gradio as gr
from PIL import Image
import numpy as np

# Fix Windows console encoding
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

# Initialize classifier globally
classifier = None
models_available = False


def load_classifier():
    """Load the classifier models."""
    global classifier, models_available
    
    if classifier is None:
        try:
            from scripts.predict import MulberryClassifier, PredictionResult
            classifier = MulberryClassifier()
            
            # Check if models are actually loaded
            models_available = (
                classifier.mulberry_model is not None or 
                classifier.health_model is not None
            )
        except Exception as e:
            print(f"⚠️  Could not load classifier: {e}")
            models_available = False
    
    return classifier


def analyze_leaf(image):
    """
    Analyze a leaf image and return results.
    
    Args:
        image: Input image from Gradio
        
    Returns:
        Tuple of (result_text, confidence_data)
    """
    if image is None:
        return "Please upload an image to analyze.", None
    
    clf = load_classifier()
    
    if clf is None or not models_available:
        return """⚠️ MODELS NOT TRAINED YET

To use this application, you need to train the models first:

1. Run: python run_all.py --prepare
2. Run: python run_all.py --train

Or simply run: python run_all.py

This will prepare your dataset and train both models.
Once trained, refresh this page and try again.""", None
    
    from scripts.predict import PredictionResult
    result = clf.predict(image)
    
    # Create detailed result text
    if result.error_message:
        return f"⚠️ Error: {result.error_message}", None
    
    # Build result message
    lines = []
    lines.append("=" * 40)
    lines.append("🔍 ANALYSIS RESULT")
    lines.append("=" * 40)
    
    if result.is_mulberry:
        lines.append("")
        lines.append("✅ LEAF TYPE: Mulberry")
        lines.append(f"   Confidence: {result.mulberry_confidence:.1%}")
        lines.append("")
        
        if result.is_healthy is not None:
            if result.is_healthy:
                lines.append("🌿 HEALTH STATUS: Healthy")
                lines.append(f"   Confidence: {result.health_confidence:.1%}")
                lines.append("")
                lines.append("💚 Great! This mulberry leaf appears healthy.")
            else:
                lines.append("🍂 HEALTH STATUS: Unhealthy")
                lines.append(f"   Confidence: {result.health_confidence:.1%}")
                lines.append("")
                lines.append("⚠️ This mulberry leaf shows signs of disease or stress.")
                lines.append("   Consider inspecting the plant for issues.")
    else:
        lines.append("")
        lines.append("❌ LEAF TYPE: Not Mulberry")
        lines.append(f"   Confidence: {result.mulberry_confidence:.1%}")
        lines.append("")
        lines.append("ℹ️ This doesn't appear to be a mulberry leaf.")
        lines.append("   Please upload a mulberry leaf image for health analysis.")
    
    lines.append("")
    lines.append("=" * 40)
    
    result_text = "\n".join(lines)
    
    # Create confidence data for display
    if result.is_mulberry and result.is_healthy is not None:
        confidence_data = {
            "Mulberry Detection": result.mulberry_confidence,
            "Health Classification": result.health_confidence
        }
    else:
        confidence_data = {
            "Mulberry Detection": result.mulberry_confidence
        }
    
    return result_text, confidence_data


def create_interface():
    """Create the Gradio interface."""
    
    # Custom CSS for beautiful styling
    custom_css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    
    .main-title {
        text-align: center;
        color: #2d5a27;
        margin-bottom: 10px;
    }
    
    .subtitle {
        text-align: center;
        color: #666;
        margin-bottom: 20px;
    }
    
    .result-box {
        background: linear-gradient(135deg, #f5f7fa 0%, #e4e8ec 100%);
        border-radius: 10px;
        padding: 20px;
        font-family: 'Consolas', monospace;
    }
    
    .footer {
        text-align: center;
        color: #888;
        margin-top: 20px;
        font-size: 0.9em;
    }
    """
    
    with gr.Blocks(title="Mulberry Leaf Analyzer") as app:
        # Header
        gr.HTML("""
            <div style="text-align: center; padding: 20px; background: linear-gradient(135deg, #2d5a27 0%, #4a7c3c 100%); border-radius: 15px; margin-bottom: 20px;">
                <h1 style="color: white; margin: 0; font-size: 2.5em;">🌿 Mulberry Leaf Analyzer</h1>
                <p style="color: #c8e6c5; margin-top: 10px; font-size: 1.1em;">
                    AI-Powered Detection & Health Classification
                </p>
            </div>
        """)
        
        # Main content
        with gr.Row():
            # Left column - Image input
            with gr.Column(scale=1):
                gr.HTML("<h3 style='color: #2d5a27;'>📸 Upload Leaf Image</h3>")
                
                image_input = gr.Image(
                    type="pil",
                    label="Upload a leaf image",
                    height=350
                )
                
                analyze_btn = gr.Button(
                    "🔍 Analyze Leaf",
                    variant="primary",
                    size="lg"
                )
                
                gr.HTML("""
                    <div style="margin-top: 15px; padding: 15px; background: #f0f8f0; border-radius: 10px; border-left: 4px solid #4a7c3c;">
                        <h4 style="color: #2d5a27; margin: 0 0 10px 0;">How it works:</h4>
                        <ol style="color: #555; margin: 0; padding-left: 20px;">
                            <li>Upload a clear image of a leaf</li>
                            <li>Our AI detects if it's a mulberry leaf</li>
                            <li>If mulberry, it classifies health status</li>
                        </ol>
                    </div>
                """)
            
            # Right column - Results
            with gr.Column(scale=1):
                gr.HTML("<h3 style='color: #2d5a27;'>📊 Analysis Results</h3>")
                
                result_output = gr.Textbox(
                    label="Detection Result",
                    lines=15,
                    max_lines=20,
                    interactive=False
                )
                
                confidence_output = gr.Label(
                    label="Confidence Scores",
                    num_top_classes=3
                )
        
        # Examples section
        gr.HTML("""
            <div style="margin-top: 30px; padding: 20px; background: #fafafa; border-radius: 10px;">
                <h3 style="color: #2d5a27; text-align: center;">📋 About This Project</h3>
                <div style="display: flex; justify-content: space-around; flex-wrap: wrap; margin-top: 15px;">
                    <div style="flex: 1; min-width: 200px; padding: 10px; text-align: center;">
                        <div style="font-size: 2em;">🎯</div>
                        <h4 style="color: #4a7c3c;">Objective 1</h4>
                        <p style="color: #666;">Detect if leaf is mulberry or not</p>
                    </div>
                    <div style="flex: 1; min-width: 200px; padding: 10px; text-align: center;">
                        <div style="font-size: 2em;">🏥</div>
                        <h4 style="color: #4a7c3c;">Objective 2</h4>
                        <p style="color: #666;">Classify healthy vs unhealthy</p>
                    </div>
                    <div style="flex: 1; min-width: 200px; padding: 10px; text-align: center;">
                        <div style="font-size: 2em;">🤖</div>
                        <h4 style="color: #4a7c3c;">Technology</h4>
                        <p style="color: #666;">Powered by YOLOv11 Deep Learning</p>
                    </div>
                </div>
            </div>
        """)
        
        # Footer
        gr.HTML("""
            <div style="text-align: center; margin-top: 20px; padding: 15px; color: #888;">
                <p>🌱 Mulberry Leaf Detection & Classification System</p>
                <p style="font-size: 0.9em;">Built with YOLOv11 • Gradio • PyTorch</p>
            </div>
        """)
        
        # Event handlers
        analyze_btn.click(
            fn=analyze_leaf,
            inputs=[image_input],
            outputs=[result_output, confidence_output]
        )
        
        # Also analyze on image upload
        image_input.change(
            fn=analyze_leaf,
            inputs=[image_input],
            outputs=[result_output, confidence_output]
        )
    
    return app


def main():
    """Launch the Gradio app."""
    print("="*50)
    print("MULBERRY LEAF ANALYZER")
    print("="*50)
    print("\nStarting web interface...")
    
    # Pre-load classifier
    load_classifier()
    
    # Create and launch app
    app = create_interface()
    app.launch(
        share=False,
        server_name="127.0.0.1",
        server_port=7860,
        show_error=True
    )


if __name__ == "__main__":
    main()


