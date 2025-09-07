import json
import albumentations as A
from albumentations.pytorch import ToTensorV2
from torch.utils.data import Dataset
from PIL import Image
import numpy as np

class MenuDataset(Dataset):
    def __init__(self, data, processor, max_length=512, augment=False):
        self.data = data
        self.processor = processor
        self.max_length = max_length
        self.augment = augment

        # Define augmentations
        self.transform = A.Compose([
            A.RandomBrightnessContrast(p=0.3),
            A.Rotate(limit=10, p=0.3),
            A.MotionBlur(p=0.2),
            A.CLAHE(p=0.2),
            A.RandomResizedCrop(height=512, width=512, scale=(0.9, 1.0), p=0.3),
            A.HorizontalFlip(p=0.2),
            A.ShiftScaleRotate(shift_limit=0.02, scale_limit=0.05, rotate_limit=5, p=0.3),
        ])

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        image = Image.open(item["image"]).convert("RGB")
        image = np.array(image)

        # Apply augmentation only on training
        if self.augment:
            image = self.transform(image=image)["image"]

        # Convert with processor
        pixel_values = self.processor(image, return_tensors="pt").pixel_values.squeeze()

        # Load JSON annotation
        with open(item["label"], "r", encoding="utf-8") as f:
            target_json = json.load(f)

        # Flatten target into a string
        text = json.dumps(target_json, ensure_ascii=False)

        labels = self.processor.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).input_ids.squeeze()

        return {"pixel_values": pixel_values, "labels": labels}
