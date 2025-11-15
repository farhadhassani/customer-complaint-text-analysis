# Refactoring Completion Guide

**Author:** Farhad Hassani

## What's Been Done ✅

1. **Package Structure Created**
   - `src/cfpb_nlp/` package with all submodules
   - All existing code copied to new structure
   - `__init__.py` files created for proper package structure

2. **Configuration System**
   - `src/cfpb_nlp/config.py` - Centralized configuration
   - Root `config.py` maintained for backward compatibility

3. **Unified Logging**
   - `src/cfpb_nlp/utils/logging.py` - Standardized logging

4. **Classical Models**
   - `src/cfpb_nlp/models/classical.py` - Unified API for classical models

5. **Project Files**
   - `pyproject.toml` - Modern Python packaging
   - `requirements-dev.txt` - Development dependencies
   - `LICENSE` - MIT License
   - `README.md` - Professional documentation

## What Needs to Be Completed 🔄

### 1. Complete Model Modules

**Transformer Module** (`src/cfpb_nlp/models/transformer.py`):
```python
def build_hf_dataset(train_df, valid_df, text_col, label_col, tokenizer, max_length):
    """Prepare Hugging Face datasets from pandas DataFrames."""
    pass

def train_transformer_model(config, train_dataset, valid_dataset):
    """Train transformer model with TrainingArguments & Trainer."""
    pass

def load_transformer_model(model_path):
    """Load trained transformer model."""
    pass

def predict_transformer(texts, model, tokenizer):
    """Make predictions with transformer model."""
    pass
```

**Multi-Task Module** (`src/cfpb_nlp/models/multitask.py`):
```python
def train_multitask_model(config, train_df, valid_df):
    """Train multi-task model (product + issue)."""
    pass

def evaluate_multitask_model(model, test_df):
    """Evaluate multi-task model."""
    pass
```

### 2. Update Scripts

All scripts in `scripts/` need import updates:

**Old:**
```python
from config import ...
from src.data import ...
from src.features import ...
from src.models import ...
```

**New:**
```python
from cfpb_nlp.config import ...
from cfpb_nlp.data import ...
from cfpb_nlp.features import ...
from cfpb_nlp.models import ...
```

**Scripts to update:**
- `scripts/run_full_pipeline.py`
- `scripts/predict.py`
- `scripts/train_transformer.py`
- `scripts/train_multitask.py`
- `scripts/train_classical.py` (create if needed)
- `scripts/test_case_analysis.py`

### 3. Update Tests

Update all test files in `tests/`:

**Old:**
```python
from src.data import ...
from src.features import ...
```

**New:**
```python
from cfpb_nlp.data import ...
from cfpb_nlp.features import ...
```

### 4. Clean Up

1. **Remove old modules** (after verifying new ones work):
   - Keep `src/cfpb_nlp/` only
   - Can remove old `src/data/`, `src/features/`, etc. after migration

2. **Organize notebooks**:
   - Move experimental notebooks to `notebooks/archive/`
   - Keep main notebooks: `01_eda.ipynb`, `02_modeling.ipynb`, `03_theory_and_modeling_rationale.ipynb`, `04_distilbert_colab_training.ipynb`

3. **Remove duplicate files**:
   - Check for old prototype scripts
   - Archive or delete obsolete files

### 5. Final Verification

```bash
# Install package
pip install -e .

# Run tests
pytest -v

# Test pipeline
python scripts/run_full_pipeline.py --model-type classical

# Test prediction
python scripts/predict.py --input "Test complaint text"
```

## Quick Fix Script

Create a script to update all imports:

```python
# scripts/update_imports.py
import re
from pathlib import Path

def update_imports(file_path):
    content = file_path.read_text()
    
    replacements = [
        (r'from config import', 'from cfpb_nlp.config import'),
        (r'from src\.', 'from cfpb_nlp.'),
        (r'import config', 'import cfpb_nlp.config'),
    ]
    
    for old, new in replacements:
        content = re.sub(old, new, content)
    
    file_path.write_text(content)

# Run on all Python files
for py_file in Path('scripts').rglob('*.py'):
    update_imports(py_file)
for py_file in Path('tests').rglob('*.py'):
    update_imports(py_file)
```

## Notes

- Root `config.py` is kept for backward compatibility
- Both old and new import styles will work during transition
- Gradually migrate to `cfpb_nlp.*` imports
- Test thoroughly after each change

