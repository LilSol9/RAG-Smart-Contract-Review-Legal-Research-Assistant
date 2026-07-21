"""
Fine-tune BERT for legal intent classification.

Loads labeled training data from the intent_training_samples table
and fine-tunes a bert-base-chinese model for 5-class intent classification.

Usage:
    python scripts/fine_tune_intent.py --epochs 5 --output data/models/intent_bert
"""

import argparse
import asyncio
import logging
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


async def load_training_data(db):
    """Load labeled training samples from the database."""
    from sqlalchemy import select
    from src.models.query import IntentTrainingSample

    result = await db.execute(
        select(IntentTrainingSample).order_by(IntentTrainingSample.id)
    )
    samples = result.scalars().all()

    texts = [s.text for s in samples]
    labels = [s.intent_label for s in samples]

    # Convert label strings to indices
    label_set = sorted(set(labels))
    label2id = {label: i for i, label in enumerate(label_set)}
    id2label = {i: label for label, i in label2id.items()}

    logger.info("Loaded %d samples, %d unique labels", len(samples), len(label_set))
    logger.info("Labels: %s", label2id)

    return texts, [label2id[l] for l in labels], label2id, id2label


def fine_tune(
    texts: list[str],
    labels: list[int],
    num_labels: int,
    id2label: dict,
    output_dir: str,
    model_name: str = "bert-base-chinese",
    epochs: int = 5,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
):
    """Fine-tune a BERT model for intent classification.

    Args:
        texts: Training texts.
        labels: Integer label indices.
        num_labels: Number of unique labels.
        id2label: Mapping from label index to label name.
        output_dir: Where to save the fine-tuned model.
        model_name: Pretrained model name.
        epochs: Number of training epochs.
        batch_size: Training batch size.
        learning_rate: Learning rate.
    """
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
        from datasets import Dataset
    except ImportError as e:
        logger.error("Required packages not installed: %s", e)
        logger.error("Install with: pip install transformers datasets torch")
        return

    # Create dataset
    dataset = Dataset.from_dict({
        "text": texts,
        "label": labels,
    })

    # Train/val split (90/10)
    dataset = dataset.train_test_split(test_size=0.1, seed=42)

    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
    )

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=128,
        )

    tokenized_train = dataset["train"].map(tokenize_function, batched=True)
    tokenized_val = dataset["test"].map(tokenize_function, batched=True)

    # Training arguments
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        warmup_ratio=0.1,
        weight_decay=0.01,
        logging_steps=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        report_to="none",
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_train,
        eval_dataset=tokenized_val,
        tokenizer=tokenizer,
    )

    # Train
    logger.info("Starting fine-tuning (%d samples, %d epochs)...",
                len(dataset["train"]), epochs)
    trainer.train()

    # Save
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    logger.info("Model saved to %s", output_dir)

    # Evaluate
    eval_results = trainer.evaluate()
    logger.info("Evaluation results: %s", eval_results)

    return eval_results


async def main():
    parser = argparse.ArgumentParser(description="Fine-tune BERT for intent classification")
    parser.add_argument("--epochs", type=int, default=5, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--output", default="data/models/intent_bert", help="Output directory")
    parser.add_argument("--model", default="bert-base-chinese", help="Pretrained model name")
    args = parser.parse_args()

    # Load data from DB
    from src.core.database import async_session_factory

    async with async_session_factory() as db:
        texts, labels, label2id, id2label = await load_training_data(db)

    if len(texts) < 10:
        logger.error(
            "Not enough training data (%d samples). "
            "Please add samples to the intent_training_samples table. "
            "Minimum 10 required, 100+ recommended.",
            len(texts),
        )
        return

    # Run fine-tuning in a thread pool
    loop = asyncio.get_running_loop()
    await loop.run_in_executor(
        None,
        fine_tune,
        texts,
        labels,
        len(label2id),
        id2label,
        args.output,
        args.model,
        args.epochs,
        args.batch_size,
        args.learning_rate,
    )


if __name__ == "__main__":
    asyncio.run(main())
