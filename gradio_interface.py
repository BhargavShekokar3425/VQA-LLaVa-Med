import os
import sys
import gradio as gr
import torch
from PIL import Image
import matplotlib.pyplot as plt
import io
import base64

from llava.model.builder import load_pretrained_model
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.mm_utils import tokenizer_image_token, process_images
from llava.conversation import conv_templates

# Global variables for model components
tokenizer = None
model = None
image_processor = None
device = None

def initialize_model():
    """Initialize the LLaVA-Med model"""
    global tokenizer, model, image_processor, device
    
    print("Initializing LLaVA-Med model...")
    
    # Check if CUDA is available
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    # Load model and tokenizer
    tokenizer, model, image_processor, context_len = load_pretrained_model(
        model_path='microsoft/llava-med-v1.5-mistral-7b',
        model_base=None,
        model_name='llava-med-v1.5-mistral-7b',
        device=device,
        load_8bit=False,
        load_4bit=False
    )
    
    # Ensure model is in correct precision
    if device == "cuda":
        model = model.half()  # Use half precision for CUDA
    else:
        model = model.float()  # Use full precision for CPU
    
    print("Model initialized successfully!")

def process_medical_image(image, questions_text, temperature=0.4, max_tokens=512):
    """
    Process medical image with questions using LLaVA-Med
    
    Args:
        image: PIL Image object
        questions_text: String containing questions separated by newlines
        temperature: Sampling temperature for generation
        max_tokens: Maximum number of tokens to generate
    
    Returns:
        formatted_response: String containing Q&A pairs
        image: Original image for display
    """
    if image is None:
        return "Please upload an image first.", None
    
    if not questions_text.strip():
        return "Please enter at least one question.", image
    
    # Parse questions from text
    questions = [q.strip() for q in questions_text.split('\n') if q.strip()]
    
    if not questions:
        return "Please enter valid questions.", image
    
    try:
        # Convert image to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        print(f"Processing image: Size: {image.size}")
        image_tensor = process_images([image], image_processor, model.config)[0]
        
        # Ensure image tensor has correct dtype
        if device == "cuda":
            image_tensor = image_tensor.half()
        else:
            image_tensor = image_tensor.float()

        # Set pad token
        model.config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

        responses = []
        
        for i, question in enumerate(questions):
            print(f"Processing question {i+1}: {question}")
            
            # Create a fresh conversation template for each question
            conv_mode = "vicuna_v1"
            conv = conv_templates[conv_mode].copy()
            roles = conv.roles

            # Insert the image token and question together
            img_placeholder = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
            full_question = img_placeholder + "\n" + question
            conv.append_message(roles[0], full_question)
            conv.append_message(roles[1], None)

            # Get prompt
            prompt = conv.get_prompt()
            print(f"Prompt length: {len(prompt)}")
            
            # Tokenize input
            input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

            # Generate response with cleared cache
            torch.cuda.empty_cache() if device == "cuda" else None
            with torch.inference_mode():
                output_ids = model.generate(
                    input_ids,
                    images=image_tensor.unsqueeze(0).to(device),
                    do_sample=True,
                    temperature=temperature,
                    num_beams=1,
                    max_new_tokens=max_tokens,
                    pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                    use_cache=False  # Disable cache to ensure fresh responses
                )
            
            # Decode response and clean it
            full_response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            # Remove the input prompt from response
            response = full_response.split(roles[1])[-1].strip() if roles[1] in full_response else full_response
            responses.append(response)
            print(f"Response {i+1} generated: {len(response)} characters")
        
        # Format the output
        formatted_response = ""
        for i, (question, response) in enumerate(zip(questions, responses)):
            formatted_response += f"**Q{i+1}:** {question}\n\n"
            formatted_response += f"**A{i+1}:** {response}\n\n"
            formatted_response += "---\n\n"
        
        return formatted_response, image
        
    except Exception as e:
        error_msg = f"Error processing image: {str(e)}"
        print(error_msg)
        return error_msg, image

def create_interface():
    """Create and configure the Gradio interface"""
    
    # Custom CSS for better styling
    css = """
    .gradio-container {
        font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
    }
    .image-container {
        max-height: 500px;
        overflow: auto;
    }
    .output-text {
        font-family: 'Courier New', monospace;
        font-size: 14px;
        line-height: 1.6;
    }
    """
    
    with gr.Blocks(css=css, title="LLaVA-Med: Medical Image Analysis") as interface:
        
        gr.Markdown("""
        # 🩺 LLaVA-Med: Medical Image Analysis Assistant
        
        Upload a medical image and ask questions about it. LLaVA-Med will analyze the image and provide detailed responses.
        
        **Supported formats:** PNG, JPG, JPEG, TIFF, BMP
        """)
        
        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("### 📤 Upload Medical Image")
                image_input = gr.Image(
                    type="pil",
                    label="Medical Image",
                    height=400
                )
                
                gr.Markdown("### ❓ Questions")
                questions_input = gr.Textbox(
                    lines=6,
                    placeholder="Enter your questions about the medical image, one per line:\n\nWhat is shown in this image?\nWhat abnormalities are visible?\nWhat is the likely diagnosis?",
                    label="Questions (one per line)",
                    value="What kind of anomaly is being depicted in the image?\nCan you give the regions where the anomaly is located?\nCan you give the possible diagnosis for the following anomaly with reference to the image and clinical context?"
                )
                
                # Advanced settings
                with gr.Accordion("⚙️ Advanced Settings", open=False):
                    temperature = gr.Slider(
                        minimum=0.1,
                        maximum=1.0,
                        value=0.4,
                        step=0.1,
                        label="Temperature (higher = more creative)",
                    )
                    max_tokens = gr.Slider(
                        minimum=128,
                        maximum=1024,
                        value=512,
                        step=64,
                        label="Max tokens per response",
                    )
                
                analyze_btn = gr.Button("🔍 Analyze Image", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear", variant="secondary")
            
            with gr.Column(scale=1):
                # Output section
                gr.Markdown("### 📋 Analysis Results")
                output_text = gr.Markdown(
                    label="Analysis Results",
                    elem_classes=["output-text"],
                    height=600
                )
                
                # Display processed image
                gr.Markdown("### 🖼️ Processed Image")
                output_image = gr.Image(
                    label="Input Image",
                    height=300,
                    elem_classes=["image-container"]
                )
        
        # Example section
        with gr.Row():
            gr.Markdown("""
            ### 📚 Example Questions:
            - What is shown in this image?
            - What abnormalities are visible in the scan?
            - What is the likely diagnosis based on the findings?
            - Where are the abnormal regions located?
            - What type of medical imaging technique was used?
            - What are the key findings in this image?
            """)
        
        # Event handlers
        analyze_btn.click(
            fn=process_medical_image,
            inputs=[image_input, questions_input, temperature, max_tokens],
            outputs=[output_text, output_image]
        )
        
        clear_btn.click(
            fn=lambda: (None, "", "", None),
            outputs=[image_input, questions_input, output_text, output_image]
        )
        
        # Footer
        gr.Markdown("""
        ---
        **⚠️ Disclaimer:** This tool is for research purposes only and should not be used for clinical decision-making. 
        Always consult with qualified medical professionals for medical diagnosis and treatment.
        
        **Model:** LLaVA-Med v1.5 (microsoft/llava-med-v1.5-mistral-7b)
        """)
    
    return interface

def main():
    """Main function to initialize model and launch interface"""
    print("Starting LLaVA-Med Web Interface...")
    
    # Initialize the model
    initialize_model()
    
    # Create and launch the interface
    interface = create_interface()
    
    # Launch with sharing enabled for external access
    interface.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=True,  # Creates a public link
        debug=True,
        show_error=True
    )

if __name__ == "__main__":
    main()