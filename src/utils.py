import os
import json

def make_dataset_json(image_dir, label_dir, output_path):
    """Creates dataset.json for Hugging Face dataset loader"""
    dataset = []
    for fname in os.listdir(image_dir):
        if fname.endswith((".jpg", ".png")):
            img_path = os.path.join(image_dir, fname)
            lbl_path = os.path.join(label_dir, fname.replace(".jpg", ".json").replace(".png", ".json"))
            if os.path.exists(lbl_path):
                dataset.append({"image": img_path, "label": lbl_path})
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(dataset, f, ensure_ascii=False, indent=2)
