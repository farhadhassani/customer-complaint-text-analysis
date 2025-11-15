# Quick Start: CPU Inference with DistilBERT

This guide will help you run inference with the DistilBERT model on your PC using CPU only.

## Step 1: Install Dependencies

Install the required Python packages:

```bash
pip install transformers torch scikit-learn
```

Or install all project dependencies:

```bash
pip install -r requirements.txt
```

## Step 2: Get the Trained Model

You have two options:

### Option A: Train in Google Colab (Recommended)

1. Open `notebooks/04_distilbert_colab_training.ipynb` in Google Colab
2. Enable GPU (Runtime → Change runtime type → GPU)
3. Upload your `complaints.csv` file
4. Run all cells to train the model
5. Download the `cfpb_distilbert_product_model.zip` file
6. Extract it to your project directory

### Option B: Use Pre-trained Model (if available)

If you already have a trained model, place it in:
```
./cfpb_distilbert_product_model/
```

The model directory should contain:
- `config.json`
- `pytorch_model.bin` (or `model.safetensors`)
- `tokenizer_config.json`
- `vocab.txt`
- `label_encoder.pkl`
- `metadata.json` (optional)

## Step 3: Run Inference

### Test with Example Complaints

```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --examples
```

### Predict a Single Complaint

```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --text "I have a complaint about my credit card statement."
```

### Predict Multiple Complaints from File

Create a file `complaints.txt` with one complaint per line:
```
I have a complaint about my credit card statement.
I applied for a mortgage modification but the bank lost my documents.
A debt collection agency has been harassing me.
```

Then run:
```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --file complaints.txt
```

## Step 4: Verify It Works

If everything is set up correctly, you should see output like:

```
================================================================================
DistilBERT Inference Script (CPU-ready)
================================================================================

Loading model from: ./cfpb_distilbert_product_model
Using device: cpu
✓ Tokenizer loaded
✓ Model loaded and moved to device
✓ Label encoder loaded (15 classes)
✓ Metadata loaded
  Model: distilbert-base-uncased
  Accuracy: 0.7850
  Macro F1: 0.6234

================================================================================
Running Inference
================================================================================

Complaint:
  I applied for a mortgage modification in March 2023 due to financial hardship. ...

Prediction:
  Product: Mortgage
  Confidence: 0.9234 (92.34%)

Top 3 Predictions:
  1. Mortgage: 0.9234 (92.34%)
  2. Credit card: 0.0456 (4.56%)
  3. Debt collection: 0.0210 (2.10%)

================================================================================
Inference Complete
================================================================================
```

## Troubleshooting

### Error: ModuleNotFoundError: No module named 'torch'

**Solution**: Install dependencies:
```bash
pip install transformers torch scikit-learn
```

### Error: Model path not found

**Solution**: 
1. Check that the model directory exists
2. Use absolute path if needed: `--model_path "C:\Users\F\Projects\Customer Complaint Text Analysis (NLP Project)\cfpb_distilbert_product_model"`
3. Make sure you extracted the zip file

### Error: CUDA not available

**Solution**: This is normal for CPU inference. The script will automatically use CPU. If you see this warning, it's safe to ignore.

### Error: Label encoder not found

**Solution**: Make sure you extracted all files from the zip file, including `label_encoder.pkl`.

## Next Steps

1. **Integrate into your application**: Use the script functions in your own code
2. **Batch processing**: Process multiple complaints at once for better performance
3. **Customize**: Adjust `--max_length`, `--top_k`, or `--batch_size` as needed

## Performance Tips

- **CPU Inference**: Works on any machine but is slower than GPU
- **Batch Size**: Use `--batch_size 8` or higher for better throughput
- **Memory**: ~2-4 GB RAM required for model loading
- **Speed**: ~10-50 complaints per second on CPU (depending on your CPU)

## Example: Use in Your Code

```python
from scripts.distilbert_inference_cpu import load_model, predict_product

# Load model
model, tokenizer, label_encoder, metadata = load_model(
    "./cfpb_distilbert_product_model", 
    device="cpu"
)

# Predict
predicted_label, confidence, top_k = predict_product(
    "Your complaint text here",
    model,
    tokenizer,
    label_encoder,
    device="cpu"
)

print(f"Predicted: {predicted_label}")
print(f"Confidence: {confidence:.2%}")
print(f"Top predictions: {top_k}")
```

## Support

For more detailed information, see:
- `scripts/DISTILBERT_INFERENCE_README.md` - Detailed documentation
- `notebooks/04_distilbert_colab_training.ipynb` - Training notebook
