import json
from PIL import Image
from transformers import DonutProcessor, VisionEncoderDecoderModel

def run_inference(image_path, model_path="./outputs/final_model"):
    processor = DonutProcessor.from_pretrained(model_path)
    model = VisionEncoderDecoderModel.from_pretrained(model_path)

    image = Image.open(image_path).convert("RGB")
    pixel_values = processor(image, return_tensors="pt").pixel_values

    generated_ids = model.generate(pixel_values, max_length=512)
    output = processor.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]

    try:
        parsed_output = json.loads(output)
    except:
        parsed_output = {"error": "Failed to parse JSON", "raw": output}

    return parsed_output

if __name__ == "__main__":
    image_path = input("📸 Enter path to menu image: ")
    result = run_inference(image_path)
    print(json.dumps(result, indent=2, ensure_ascii=False))
