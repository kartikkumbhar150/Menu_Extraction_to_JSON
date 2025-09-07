import yaml
from transformers import DonutProcessor, VisionEncoderDecoderModel, Seq2SeqTrainer, Seq2SeqTrainingArguments
from datasets import load_dataset, DatasetDict
from dataset import MenuDataset

def load_config(path="configs/training_config.yaml"):
    with open(path, "r") as f:
        return yaml.safe_load(f)

def main():
    # Load config
    cfg = load_config()

    # Load processor and model
    model_name = "naver-clova-ix/donut-base"
    processor = DonutProcessor.from_pretrained(model_name)
    model = VisionEncoderDecoderModel.from_pretrained(model_name)

    # Load your dataset (expects a Hugging Face-style dataset dict)
    dataset = load_dataset("json", data_files={
        "train": "data/train/dataset.json",
        "validation": "data/val/dataset.json"
    })

    train_dataset = MenuDataset(dataset["train"], processor, max_length=cfg["max_length"], augment=True)
    val_dataset = MenuDataset(dataset["validation"], processor, max_length=cfg["max_length"], augment=False)

    training_args = Seq2SeqTrainingArguments(
        output_dir="./outputs/checkpoints",
        per_device_train_batch_size=cfg["batch_size"],
        per_device_eval_batch_size=cfg["batch_size"],
        learning_rate=cfg["learning_rate"],
        num_train_epochs=cfg["num_train_epochs"],
        logging_steps=cfg["logging_steps"],
        save_steps=cfg["save_steps"],
        save_total_limit=cfg["save_total_limit"],
        evaluation_strategy="steps",
        predict_with_generate=True,
        fp16=True
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=processor.tokenizer,
    )

    trainer.train()
    trainer.save_model("./outputs/final_model")

if __name__ == "__main__":
    main()







