# DistilBERT Inference Script (CPU-ready)

This script allows you to run inference with a fine-tuned DistilBERT model on your local PC using CPU only.

## Prerequisites

1. **Trained Model**: You need to have trained the model in Google Colab and downloaded it. The model should be in a directory containing:
   - `config.json` (model configuration)
   - `pytorch_model.bin` or `model.safetensors` (model weights)
   - `tokenizer files` (vocab.json, tokenizer_config.json, etc.)
   - `label_encoder.pkl` (label encoder for decoding predictions)
   - `metadata.json` (model metadata, optional)

2. **Python Dependencies**: Install the required packages:
   ```bash
   pip install transformers torch scikit-learn
   ```

   Or install all project dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Basic Usage (Example Complaints)

Run inference on example complaints:
```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --examples
```

### Single Complaint Text

Predict a single complaint:
```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --text "Your complaint text here"
```

### Multiple Complaints from File

Create a text file with one complaint per line:
```bash
python scripts/distilbert_inference_cpu.py --model_path ./cfpb_distilbert_product_model --file complaints.txt
```

### Custom Options

```bash
python scripts/distilbert_inference_cpu.py \
    --model_path ./cfpb_distilbert_product_model \
    --text "Your complaint text" \
    --device cpu \
    --max_length 256 \
    --top_k 3 \
    --batch_size 8
```

## Arguments

- `--model_path`: Path to the directory containing the saved model (default: `./cfpb_distilbert_product_model`)
- `--text`: Single complaint text to predict
- `--file`: Path to a file containing complaint texts (one per line)
- `--examples`: Run inference on example complaints
- `--device`: Device to run inference on (`cpu` or `cuda`, default: `cpu`)
- `--max_length`: Maximum sequence length (default: `256`)
- `--top_k`: Number of top predictions to return (default: `3`)
- `--batch_size`: Batch size for batch inference (default: `8`)

## Example Output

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

## Getting the Model

1. **Train in Google Colab**: 
   - Open `notebooks/04_distilbert_colab_training.ipynb` in Google Colab
   - Enable GPU (Runtime → Change runtime type → GPU)
   - Upload your `complaints.csv` file
   - Run all cells to train the model
   - Download the `cfpb_distilbert_product_model.zip` file

2. **Extract the Model**:
   ```bash
   unzip cfpb_distilbert_product_model.zip
   ```
   Or on Windows:
   - Right-click the zip file → Extract All
   - Extract to your project directory

3. **Verify Model Files**:
   The extracted folder should contain:
   - `config.json`
   - `pytorch_model.bin` (or `model.safetensors`)
   - `tokenizer_config.json`
   - `vocab.txt`
   - `label_encoder.pkl`
   - `metadata.json`

## Troubleshooting

### Model Not Found
If you get an error like `Model path not found`, make sure:
- The model directory exists
- The path is correct (use absolute path if needed)
- The model files are extracted from the zip file

### CUDA Not Available
If you specify `--device cuda` but CUDA is not available, the script will automatically fall back to CPU.

### Memory Issues
If you encounter memory issues:
- Reduce `--batch_size` (default: 8)
- Reduce `--max_length` (default: 256)
- Process complaints in smaller batches

### Import Errors
If you get import errors:
```bash
pip install transformers torch scikit-learn
```

## Performance Notes

- **CPU Inference**: Slower than GPU but works on any machine
- **Batch Processing**: More efficient for multiple complaints
- **Memory Usage**: ~2-4 GB RAM for model loading
- **Inference Speed**: ~10-50 complaints per second on CPU (depending on CPU)

## Integration

You can also import and use the functions in your own code:

```python
from scripts.distilbert_inference_cpu import load_model, predict_product

# Load model
model, tokenizer, label_encoder, metadata = load_model("./cfpb_distilbert_product_model", device="cpu")

# Predict
predicted_label, confidence, top_k = predict_product(
    "Your complaint text here",
    model,
    tokenizer,
    label_encoder,
    device="cpu"
)

print(f"Predicted: {predicted_label} (confidence: {confidence:.2%})")
```

## Notes

- The script automatically uses CPU by default
- It works on both Windows and Linux/Mac
- The model file size is typically ~250-300 MB
- First-time loading may take a few seconds to download tokenizer files

## Support

For issues or questions:
1. Check that all model files are present
2. Verify Python dependencies are installed
3. Check that the model path is correct
4. Review the error messages for specific issues
