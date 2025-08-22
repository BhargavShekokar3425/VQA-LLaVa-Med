# import os
# import sys

# # First, you need to run these commands in your terminal:
# # pip uninstall bitsandbytes -y
# # pip install bitsandbytes --upgrade --force-reinstall --no-cache-dir

# # Remove all CUDA blocking environment variables
# # os.environ["BNB_CUDA_VERSION"] = ""
# # os.environ["CUDA_VISIBLE_DEVICES"] = ""
# # os.environ["BITSANDBYTES_NOWELCOME"] = "1"
# # os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# # Remove the mock modules
# # sys.modules['bitsandbytes'] = MockBitsAndBytes()
# # sys.modules['bitsandbytes.nn'] = MockBitsAndBytes()

# import torch

# from llava.model.builder import load_pretrained_model
# from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
# from llava.mm_utils import tokenizer_image_token, process_images
# from llava.conversation import conv_templates
# from PIL import Image
# import matplotlib.pyplot as plt

# # Check if CUDA is available
# device = "cuda" if torch.cuda.is_available() else "cpu"
# print(f"Using device: {device}")
# print(f"CUDA available: {torch.cuda.is_available()}")
# if torch.cuda.is_available():
#     print(f"CUDA device count: {torch.cuda.device_count()}")
#     print(f"Current CUDA device: {torch.cuda.current_device()}")

# # Load model and tokenizer
# tokenizer, model, image_processor, context_len = load_pretrained_model(
#     model_path='microsoft/llava-med-v1.5-mistral-7b',
#     model_base=None,
#     model_name='llava-med-v1.5-mistral-7b',
#     device=device,
#     load_8bit=False,
#     load_4bit=False
# )

# # Ensure model is in float32 to avoid dtype mismatch
# if device == "cuda":
#     model = model.half()  # Use half precision for CUDA
# else:
#     model = model.float()  # Use full precision for CPU


# # Function for multi-question inference
# def infer_llava_med(image_path, list_of_questions):
#     # Load and process the image
#     image = Image.open(image_path).convert("RGB")
#     image_tensor = process_images([image], image_processor, model.config)[0]
    
#     # Ensure image tensor has correct dtype
#     if device == "cuda":
#         image_tensor = image_tensor.half()
#     else:
#         image_tensor = image_tensor.float()

#     # Set pad token
#     model.config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

#     responses = []
    
#     for question in list_of_questions:
#         # Select conversation template (fresh for each question)
#         conv_mode = "vicuna_v1"
#         conv = conv_templates[conv_mode].copy()
#         roles = conv.roles

#         # Insert the image token and question
#         img_placeholder = DEFAULT_IM_START_TOKEN + DEFAULT_IMAGE_TOKEN + DEFAULT_IM_END_TOKEN
#         conv.append_message(roles[0], img_placeholder + "\n" + question)
#         conv.append_message(roles[1], None)

#         # Get prompt
#         prompt = conv.get_prompt()
        
#         # Tokenize input
#         input_ids = tokenizer_image_token(prompt, tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(device)

#         # Generate response
#         with torch.inference_mode():
#             output_ids = model.generate(
#                 input_ids,
#                 images=image_tensor.unsqueeze(0).to(device),
#                 do_sample=True,
#                 temperature=0.2,
#                 num_beams=1,
#                 max_new_tokens=1024,
#                 pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id
#             )
        
#         # Decode response
#         response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
#         responses.append(response)
    
#     return responses

# def analyze_mri_with_questions(image_path, questions):
#     """
#     Loads an MRI image, displays it using PIL and matplotlib,
#     sends questions to LLaVA-Med model, and prints the responses.
    
#     Parameters:
#     - image_path: str, path to the MRI image.
#     - questions: list of str, questions to ask about the image.
#     """
#     # Load and display the image
#     img = Image.open(image_path)
#     plt.imshow(img)
#     plt.axis('off')
#     plt.title("MRI Image Analysis")
#     plt.show()

#     # Ask questions and get answers
#     responses = infer_llava_med(image_path, questions)

#     # Print Q&A
#     for i, (q, r) in enumerate(zip(questions, responses)):
#         print(f"Q{i+1}: {q}")
#         print(f"A{i+1}: {r}\n")

# image_path = "image.png"
# questions = [
#     "What is shown in this image?",
#     "There are abnomalities pointed by the white arrows in the image. What are they?",
#     "Can you give the possible diagnosis about low back pain of which type and which cause from the image?"
# ]

# analyze_mri_with_questions(image_path, questions)

# # # the image is focal disk bulge, but predicted discitis and osteomyelitis

# # image_path = "/kaggle/input/lumbar-mri-test/mri-annual-tear-t2-axial.jpg"
# # questions = [
# #     "What is shown in this image?",
# #     "There are abnomalities pointed by the white arrows in the image. What are they?",
# #     "Can you give the possible diagnosis about low back pain of which type and which cause from the image?"
# # ]

# # analyze_mri_with_questions(image_path, questions)


import os
import sys

# First, you need to run these commands in your terminal:
# pip uninstall bitsandbytes -y
# pip install bitsandbytes --upgrade --force-reinstall --no-cache-dir

# Remove all CUDA blocking environment variables
# os.environ["BNB_CUDA_VERSION"] = ""
# os.environ["CUDA_VISIBLE_DEVICES"] = ""
# os.environ["BITSANDBYTES_NOWELCOME"] = "1"
# os.environ["TRANSFORMERS_VERBOSITY"] = "error"

# Remove the mock modules
# sys.modules['bitsandbytes'] = MockBitsAndBytes()
# sys.modules['bitsandbytes.nn'] = MockBitsAndBytes()

import torch

from llava.model.builder import load_pretrained_model
from llava.constants import IMAGE_TOKEN_INDEX, DEFAULT_IMAGE_TOKEN, DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN
from llava.mm_utils import tokenizer_image_token, process_images
from llava.conversation import conv_templates
from PIL import Image
import matplotlib.pyplot as plt

# Check if CUDA is available
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"CUDA device count: {torch.cuda.device_count()}")
    print(f"Current CUDA device: {torch.cuda.current_device()}")

# Load model and tokenizer
tokenizer, model, image_processor, context_len = load_pretrained_model(
    model_path='microsoft/llava-med-v1.5-mistral-7b',
    model_base=None,
    model_name='llava-med-v1.5-mistral-7b',
    device=device,
    load_8bit=False,
    load_4bit=False
)

# Ensure model is in float32 to avoid dtype mismatch
if device == "cuda":
    model = model.half()  # Use half precision for CUDA
else:
    model = model.float()  # Use full precision for CPU


# Function for multi-question inference
def infer_llava_med(image_path, list_of_questions):
    # Load and process the image
    image = Image.open(image_path).convert("RGB")
    print(f"Processing image: {image_path}, Size: {image.size}")
    image_tensor = process_images([image], image_processor, model.config)[0]
    
    # Ensure image tensor has correct dtype
    if device == "cuda":
        image_tensor = image_tensor.half()
    else:
        image_tensor = image_tensor.float()

    # Set pad token
    model.config.pad_token_id = tokenizer.pad_token_id or tokenizer.eos_token_id

    responses = []
    
    for i, question in enumerate(list_of_questions):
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
                temperature=0.4,  # Slightly higher temperature for more variation
                num_beams=1,
                max_new_tokens=512,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                use_cache=False  # Disable cache to ensure fresh responses
            )
        
        # Decode response and clean it
        full_response = tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        # Remove the input prompt from response
        response = full_response.split(roles[1])[-1].strip() if roles[1] in full_response else full_response
        responses.append(response)
        print(f"Response {i+1} generated: {len(response)} characters")
    
    return responses

def analyze_mri_with_questions(image_path, questions):
    """
    Loads an MRI image, displays it using PIL and matplotlib,
    sends questions to LLaVA-Med model, and prints the responses.
    
    Parameters:
    - image_path: str, path to the MRI image.
    - questions: list of str, questions to ask about the image.
    """
    # Load and display the image
    img = Image.open(image_path)
    plt.imshow(img)
    plt.axis('off')
    plt.title("MRI Image Analysis")
    plt.show()

    # Ask questions and get answers
    responses = infer_llava_med(image_path, questions)

    # Print Q&A
    for i, (q, r) in enumerate(zip(questions, responses)):
        print(f"Q{i+1}: {q}")
        print(f"A{i+1}: {r}\n")

image_path = "img3.png"
questions = [
    "What is kind of anomaly is being depicted in the image?",
    "Can you give the regions where the anomaly is located?",
    "Can you give the possible diagnosis for the following anomaly with reference to the image and clinical context?"
]

analyze_mri_with_questions(image_path, questions)

# # the image is focal disk bulge, but predicted discitis and osteomyelitis

# image_path = "/kaggle/input/lumbar-mri-test/mri-annual-tear-t2-axial.jpg"
# questions = [
#     "What is shown in this image?",
#     "There are abnomalities pointed by the white arrows in the image. What are they?",
#     "Can you give the possible diagnosis about low back pain of which type and which cause from the image?"
# ]

# analyze_mri_with_questions(image_path, questions)