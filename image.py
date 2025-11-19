import torch
import requests
from PIL import Image
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

print("Loading models...")
model_name = "nlpconnect/vit-gpt2-image-captioning"
model = VisionEncoderDecoderModel.from_pretrained(model_name)
feature_extractor = ViTImageProcessor.from_pretrained(model_name)
tokenizer = AutoTokenizer.from_pretrained(model_name)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

def predict_caption(image_source):
    try:
        if image_source.startswith(("http://", "https://")):
            image = Image.open(requests.get(image_source, stream=True).raw)
        else:
            image = Image.open(image_source)

        if image.mode != "RGB":
            image = image.convert(mode="RGB")

    except Exception as e:
        return f"Error: Could not open image. Details: {e}"

    pixel_values = feature_extractor(images=[image], return_tensors="pt").pixel_values
    pixel_values = pixel_values.to(device)

    output_ids = model.generate(pixel_values, max_length=16, num_beams=4)
    preds = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
    
    return preds[0]

if __name__ == "__main__":
    print("\n" + "="*40)
    print(" IMAGE CAPTIONING AI ")
    print("="*40)
    
    user_input = input("Paste your image Path or URL here: ").strip()
    
    user_input = user_input.strip("'").strip('"')

    if user_input:
        print(f"\nAnalyzing...")
        caption = predict_caption(user_input)
        
        print("\n" + "-" * 30)
        print(f"Generated Caption: {caption}")
        print("-" * 30 + "\n")
    else:
        print("No input provided. Exiting.")