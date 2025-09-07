import cv2
import pytesseract
import re
import json
import os

# If tesseract is not in PATH, set its installed location
# Example (Windows): r"C:\Program Files\Tesseract-OCR\tesseract.exe"
pytesseract.pytesseract.tesseract_cmd = r"tesseract"

RAW_DIR = "data/raw"
LABELS_DIR = "data/train/labels"


def extract_menu_items(text):
    """
    Extract menu items from OCR text.
    Detects category (Veg/Non-Veg) and subcategory (Main Course, Dessert, etc.).
    If only one heading is found, it is used as the category.
    """
    items = []
    lines = [line.strip() for line in text.split("\n") if line.strip()]

    current_category = ""
    current_subcategory = ""

    found_main_category = False
    found_sub_category = False

    for line in lines:
        clean_line = re.sub(r"[^a-zA-Z0-9\s]", "", line).strip()

        if not clean_line:
            continue

        # Detect Veg/Non-Veg category
        if clean_line.lower() in ["veg", "non veg", "non-veg", "vegetarian", "nonvegetarian"]:
            current_category = clean_line.title()
            found_main_category = True
            continue

        # Detect subcategory (Main Course, Starters, Dessert, etc.)
        if any(word in clean_line.lower() for word in ["course", "starter", "dessert", "drink", "soup", "rice", "bread"]):
            if found_main_category:
                current_subcategory = clean_line.title()
                found_sub_category = True
            else:
                # If no main category found, treat this as category
                current_category = clean_line.title()
                found_main_category = True
            continue

        # Detect items with prices (at end of line)
        price_match = re.search(r"(\d{2,4})$", clean_line)
        if price_match:
            price = int(price_match.group(1))
            name = clean_line[:price_match.start()].strip()

            items.append({
                "category": current_category if current_category else "",
                "subCategory": current_subcategory if current_subcategory else "",
                "name": name,
                "price": price
            })

    return items


def process_menu_image(image_path, output_dir=LABELS_DIR):
    img = cv2.imread(image_path)

    if img is None:
        print(f"Could not load image: {image_path}")
        return None

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # Run OCR
    ocr_text = pytesseract.image_to_string(gray)

    # Extract items
    items = extract_menu_items(ocr_text)

    # Save to JSON
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    output_path = os.path.join(output_dir, f"{base_name}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(items, f, indent=2, ensure_ascii=False)

    print(f"Processed: {image_path} → {output_path}")
    return output_path


def process_all_images(input_dir=RAW_DIR, output_dir=LABELS_DIR):
    for file_name in os.listdir(input_dir):
        if file_name.lower().endswith((".jpg", ".jpeg", ".png")):
            image_path = os.path.join(input_dir, file_name)
            process_menu_image(image_path, output_dir)


if __name__ == "__main__":
    process_all_images()
