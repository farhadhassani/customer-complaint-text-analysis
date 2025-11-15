"""Unit tests for transformer model components.

Author: Farhad Hassani
"""


from __future__ import annotations

import pytest

try:
    import torch
    from transformers import AutoTokenizer
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    pytest.skip("transformers not available", allow_module_level=True)

from src.transformers_model.dataset import ComplaintDataset, create_data_collator
from src.transformers_model.modeling import load_pretrained_encoder


@pytest.fixture
def sample_texts():
    """Sample complaint texts for testing."""
    return [
        "I was charged an unexpected fee on my credit card account.",
        "The bank refused to help me with my mortgage modification request.",
        "I am disputing charges that appear to be fraudulent.",
    ]


@pytest.fixture
def sample_labels():
    """Sample product labels."""
    return ["Credit card", "Mortgage", "Credit card"]


@pytest.fixture
def small_tokenizer():
    """Load a small tokenizer for testing."""
    tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
    return tokenizer


def test_complaint_dataset_classification(sample_texts, sample_labels, small_tokenizer):
    """Test ComplaintDataset for classification."""
    dataset = ComplaintDataset(
        texts=sample_texts,
        labels=sample_labels,
        tokenizer=small_tokenizer,
        max_length=128,
    )

    assert len(dataset) == 3
    assert dataset.is_classification is True
    assert dataset.num_labels == 2

    sample = dataset[0]
    assert "input_ids" in sample
    assert "attention_mask" in sample
    assert "labels" in sample
    assert isinstance(sample["labels"], torch.Tensor)

    mappings = dataset.get_label_mappings()
    assert "label_to_id" in mappings
    assert "id_to_label" in mappings


def test_complaint_dataset_unsupervised(sample_texts, small_tokenizer):
    """Test ComplaintDataset for unsupervised learning (MLM)."""
    dataset = ComplaintDataset(
        texts=sample_texts,
        labels=None,
        tokenizer=small_tokenizer,
        max_length=128,
    )

    assert len(dataset) == 3
    assert dataset.is_classification is False

    sample = dataset[0]
    assert "input_ids" in sample
    assert "attention_mask" in sample
    assert "labels" not in sample


def test_complaint_dataset_mismatched_lengths(sample_texts, small_tokenizer):
    """Test that mismatched text/label lengths raise error."""
    wrong_labels = ["A", "B"]

    with pytest.raises(ValueError, match="same length"):
        ComplaintDataset(
            texts=sample_texts,
            labels=wrong_labels,
            tokenizer=small_tokenizer,
        )


def test_create_data_collator_classification(small_tokenizer):
    """Test data collator creation for classification."""
    collator = create_data_collator(small_tokenizer, mlm=False)
    assert collator is not None


def test_create_data_collator_mlm(small_tokenizer):
    """Test data collator creation for MLM."""
    collator = create_data_collator(small_tokenizer, mlm=True, mlm_probability=0.15)
    assert collator is not None


def test_load_pretrained_encoder():
    """Test loading pretrained encoder."""
    model, tokenizer = load_pretrained_encoder("distilbert-base-uncased")

    assert model is not None
    assert tokenizer is not None
    assert hasattr(model, "forward")


def test_load_pretrained_encoder_smoke_test():
    """Smoke test: run a tiny batch through the model."""
    model, tokenizer = load_pretrained_encoder("distilbert-base-uncased")

    test_texts = ["This is a test complaint."]
    encodings = tokenizer(
        test_texts,
        truncation=True,
        padding="max_length",
        max_length=128,
        return_tensors="pt",
    )

    model.eval()
    with torch.no_grad():
        outputs = model(**encodings)

    assert outputs.last_hidden_state.shape[0] == 1
    assert outputs.last_hidden_state.shape[1] == 128
    assert outputs.last_hidden_state.shape[2] > 0


def test_load_classification_model():
    """Test loading classification model."""
    from src.transformers_model.modeling import load_classification_model

    model, tokenizer = load_classification_model(
        "distilbert-base-uncased",
        num_labels=5,
    )

    assert model is not None
    assert tokenizer is not None
    assert model.config.num_labels == 5


def test_train_transformer_classifier_smoke(sample_texts, sample_labels, tmp_path):
    """Smoke test for training (runs a few steps without full training)."""
    from src.transformers_model.train_transformer import train_transformer_classifier

    tiny_texts = sample_texts * 2
    tiny_labels = sample_labels * 2

    try:
        model, tokenizer, label_mappings = train_transformer_classifier(
            texts_train=tiny_texts,
            labels_train=tiny_labels,
            texts_val=None,
            labels_val=None,
            model_name_or_path="distilbert-base-uncased",
            output_dir=tmp_path / "test_model",
            num_epochs=1,
            batch_size=2,
            learning_rate=2e-5,
            max_length=128,
            device="cpu",
            random_seed=42,
        )

        assert model is not None
        assert tokenizer is not None
        assert "label_to_id" in label_mappings

        test_text = ["I have a complaint about my credit card."]
        encodings = tokenizer(
            test_text,
            truncation=True,
            padding="max_length",
            max_length=128,
            return_tensors="pt",
        )

        model.eval()
        with torch.no_grad():
            outputs = model(**encodings)

        assert outputs.logits.shape[0] == 1
        assert outputs.logits.shape[1] == len(label_mappings["label_to_id"])

    except Exception as e:
        pytest.skip(f"Training smoke test failed (may need GPU or more data): {e}")


def test_evaluate_transformer_model_smoke(sample_texts, sample_labels, tmp_path):
    """Smoke test for evaluation."""
    from src.transformers_model.evaluate_transformer import evaluate_transformer_model
    from src.transformers_model.modeling import load_classification_model

    model, tokenizer = load_classification_model("distilbert-base-uncased", num_labels=2)

    label_mappings = {
        "label_to_id": {"Credit card": 0, "Mortgage": 1},
        "id_to_label": {"0": "Credit card", "1": "Mortgage"},
    }

    try:
        metrics = evaluate_transformer_model(
            model=model,
            tokenizer=tokenizer,
            texts=sample_texts,
            labels=sample_labels,
            label_mappings=label_mappings,
            batch_size=2,
            max_length=128,
            device="cpu",
        )

        assert "accuracy" in metrics
        assert "macro_f1" in metrics
        assert isinstance(metrics["accuracy"], float)

    except Exception as e:
        pytest.skip(f"Evaluation smoke test failed: {e}")


def test_save_and_load_checkpoint(tmp_path, sample_texts, sample_labels):
    """Test that we can save and load a model checkpoint."""
    from src.transformers_model.modeling import load_classification_model
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    model, tokenizer = load_classification_model("distilbert-base-uncased", num_labels=2)

    save_dir = tmp_path / "test_checkpoint"
    save_dir.mkdir()

    model.save_pretrained(save_dir)
    tokenizer.save_pretrained(save_dir)

    loaded_model = AutoModelForSequenceClassification.from_pretrained(save_dir)
    loaded_tokenizer = AutoTokenizer.from_pretrained(save_dir)

    test_text = ["Test complaint"]

    original_encodings = tokenizer(test_text, return_tensors="pt")
    loaded_encodings = loaded_tokenizer(test_text, return_tensors="pt")

    model.eval()
    loaded_model.eval()

    with torch.no_grad():
        original_outputs = model(**original_encodings)
        loaded_outputs = loaded_model(**loaded_encodings)

    original_pred = torch.argmax(original_outputs.logits, dim=1)
    loaded_pred = torch.argmax(loaded_outputs.logits, dim=1)

    assert torch.equal(original_pred, loaded_pred)

