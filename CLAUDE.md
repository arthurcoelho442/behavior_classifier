# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Projeto Jair is a dementia patient monitoring system using IoT and AI. The project has two independent ML modules for detecting dangerous behaviors from patient speech:

- **llm-v2/** - TensorFlow classifier optimized for ESP32 (RECOMMENDED for ESP32 deployment)
- **llm/** - Llama-3-8B generative model fine-tuned with LoRA (requires GPU)
- **sensor_monitoring/** - Multi-sensor anomaly detection (currently on standby)

## Common Development Commands

### llm-v2 (TensorFlow/CPU - Recommended for ESP32)

This is a behavior **classifier** (not generative) that categorizes patient utterances into 3 classes: safe (0), warning (1), critical (2).

```bash
# Navigate to llm-v2 directory
cd llm-v2

# Setup virtual environment (first time only)
py -3.10 -m venv .venv
# Windows:
.\.venv\Scripts\activate.bat
# Linux:
source .venv/bin/activate

# Install dependencies (CPU only - no GPU required)
pip install --upgrade pip
pip install -r requirements.txt

# Full pipeline (prepare → train → convert → test → export)
python main.py run

# Full pipeline with specific model type
python main.py run --model-type simple   # Lightest for ESP32 (~633KB)
python main.py run --model-type gru      # Medium size
python main.py run --model-type lstm     # Highest accuracy

# Individual steps
python main.py prepare                    # Prepare dataset
python main.py train --model-type simple  # Train classifier (CPU)
python main.py convert                    # Convert to TFLite + quantize
python main.py test                       # Test on sample phrases
python main.py infer "I don't know where I am"  # Single inference
python main.py export_vocab               # Export vocabulary.h for ESP32

# Key outputs
# - outputs/behavior_model.keras          # Trained Keras model
# - outputs/behavior_model_quantized.tflite  # For ESP32 (~633KB INT8)
# - esp32_behavior_classifier/vocabulary.h   # C++ vocabulary
# - esp32_tflite_micro/model_data.h          # C array for TFLite Micro
# - logs/pipeline_run_*.txt                  # Full pipeline logs
```

### llm (Llama-3-8B - GPU Required)

This is a **generative** model that generates risk assessment text responses.

```bash
# Navigate to llm directory
cd llm

# IMPORTANT: Use Google Colab for training (requires GPU)
# Upload finetuning2.ipynb to Google Colab
# Runtime → Change runtime type → GPU (Tesla T4)

# Local usage (testing/inference only - model must be pre-trained)
pip install -r requirements.txt

# Train (requires NVIDIA GPU with CUDA)
python main.py train

# Test pre-trained model
python main.py test

# Single inference
python main.py infer "Who are you? Get out!"

# Key outputs
# - outputs/behavior_model_finetuned/  # Fine-tuned model
# - logs/training_loss.png             # Training curve
```

### Virtual Environment Management

```bash
# Activate virtual environment
# Windows:
.\.venv\Scripts\activate.bat
# Linux:
source .venv/bin/activate

# Deactivate
deactivate
```

## Architecture

### llm-v2 Architecture (TensorFlow Classifier)

**Data Flow:**
1. **Dataset Processing** ([data_processor.py](llm-v2/src/data_processor.py))
   - Input: `data/balanced_behavior_dataset.json`
   - Extracts patient utterances from `<human>:` tags
   - Creates vocabulary (top 5000 words by default)
   - Converts text to padded sequences (50 integers)
   - Output: `data/processed/full_data.npz` (X, y arrays)

2. **Model Training** ([behavior_classifier.py](llm-v2/src/models/behavior_classifier.py))
   - Three model architectures available:
     - **simple**: Embedding → GlobalMaxPooling → Dense layers (~640k params, ~633KB quantized)
     - **gru**: Embedding → GRU(48) → Dense layers
     - **lstm**: Embedding → LSTM(64) → Dense layers
   - Loss: Sparse categorical crossentropy
   - Optimizer: Adam
   - Regularization: L2 + Dropout + Class weights
   - Output: `outputs/behavior_model.keras`

3. **TFLite Conversion** (BehaviorClassifier.convert_to_tflite)
   - FLOAT32 version: `behavior_model.tflite` (~2.5MB)
   - INT8 quantized: `behavior_model_quantized.tflite` (~633KB) - **Use this for ESP32**
   - Uses representative dataset calibration for quantization

4. **ESP32 Export**
   - `vocabulary.h`: C++ header with word-to-index mapping
   - `model_data.h`: TFLite model as C array for TFLite Micro

**Configuration** ([settings.py](llm-v2/src/config/settings.py)):
- Configured via `.env` file or defaults
- `MAX_WORDS=5000`: Vocabulary size
- `MAX_SEQUENCE_LENGTH=50`: Input sequence length
- `EMBEDDING_DIM=64`: Embedding dimensions
- `EPOCHS=20`, `BATCH_SIZE=32`, `LEARNING_RATE=0.001`

**Class Labels:**
- 0 = safe: Normal conversation, greetings, daily activities
- 1 = warning: Forgetfulness, medication concerns, discomfort, refusal
- 2 = critical: Severe disorientation, paranoia/aggression, overdose risk, escape risk

### llm Architecture (Llama-3-8B Generative)

**Data Flow:**
1. **Model Initialization** ([behavior_model.py](llm/src/models/behavior_model.py))
   - Base: `unsloth/llama-3-8b-bnb-4bit` (4-bit quantized Llama-3-8B)
   - Memory optimization: 4-bit quantization (~8GB → ~2GB VRAM)

2. **LoRA Fine-tuning**
   - Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
   - LoRA rank (r): 16, alpha: 16, dropout: 0
   - Optimizer: AdamW 8-bit
   - Training: 60 steps (default), batch size 2, gradient accumulation 4

3. **Dataset Format** (dangerous_behavior_dataset_large.json):
   ```json
   {
     "text": "<human>: [patient utterance]\n<bot>: [risk assessment]",
     "metadata": {"label": "dangerous", "category": "disorientation"}
   }
   ```

4. **Inference**
   - Input: `<human>: [utterance]\n<bot>:`
   - Output: Generated risk assessment text (30 tokens max)

**Key Differences Between llm and llm-v2:**

| Feature | llm (Llama) | llm-v2 (TensorFlow) |
|---------|-------------|---------------------|
| Type | Generative LLM | Classifier |
| Output | Generated text | Class (0/1/2) + probabilities |
| Size | ~8GB (~2GB 4-bit) | ~633KB (quantized) |
| GPU | Required (CUDA) | Not required (CPU only) |
| ESP32 | Not feasible | Optimized for ESP32 |
| Training | Google Colab | Local CPU |
| Framework | Unsloth/Transformers | TensorFlow/Keras |

### sensor_monitoring (On Standby)

Planned multi-sensor anomaly detection system using:
- SPH0645LM4H-B: Microphone (fall detection, speech recognition)
- VEML7700-TR: Light sensor (sleep patterns)
- AS7341-DLGT: Optical sensor (circadian rhythm)
- SHTC1: Temperature/humidity (comfort monitoring)
- DPS368XTSA1: Pressure sensor (fall detection)
- SGP40-D-R4: Air quality (cognitive impact)

Currently paused - focus is on llm-v2 for ESP32 deployment.

## Project Structure

```
Projeto-Jair/
├── llm-v2/                    # TensorFlow classifier (RECOMMENDED FOR ESP32)
│   ├── src/
│   │   ├── config/settings.py      # Configuration (.env)
│   │   ├── data_processor.py       # Dataset processing
│   │   └── models/behavior_classifier.py  # TF model
│   ├── data/
│   │   ├── balanced_behavior_dataset.json  # Training data
│   │   └── processed/              # Processed .npz files
│   ├── outputs/                    # Trained models (.keras, .tflite)
│   ├── logs/                       # Pipeline execution logs
│   ├── main.py                     # CLI interface
│   ├── requirements.txt            # CPU-only dependencies
│   └── .env                        # Configuration overrides
│
├── llm/                       # Llama-3-8B generative (GPU REQUIRED)
│   ├── src/
│   │   ├── config/settings.py      # Configuration
│   │   └── models/behavior_model.py  # Llama model wrapper
│   ├── data/dangerous_behavior_dataset_large.json
│   ├── outputs/behavior_model_finetuned/  # Saved model
│   ├── logs/training_loss.png
│   ├── main.py                     # CLI interface
│   ├── finetuning2.ipynb           # Google Colab notebook
│   ├── requirements.txt            # GPU dependencies
│   └── alternativas/               # Alternative ESP32 implementations
│       ├── esp32-llm-main/         # C implementation
│       └── esp-mcp-main/           # MCP tools
│
├── sensor_monitoring/         # Multi-sensor anomaly detection (STANDBY)
│   └── anomaly_detection/
│
└── .venv/                     # Python virtual environment
```

## Development Guidelines

### Model Selection
- **For ESP32 deployment**: Use llm-v2 with `--model-type simple`
- **For higher accuracy on server**: Use llm-v2 with `--model-type lstm`
- **For research/experimentation**: Use llm (requires GPU)

### Working with llm-v2
- Model type choice: `simple` (lightest, ~633KB) → `gru` → `lstm` (most accurate)
- Always run full pipeline with `python main.py run` after dataset changes
- Pipeline logs are saved to `logs/pipeline_run_*.txt` for debugging
- Dataset is at `data/balanced_behavior_dataset.json` (not the `_large.json` version)
- Vocabulary is automatically built from dataset (no manual management needed)
- For ESP32: use `behavior_model_quantized.tflite` (INT8, ~633KB)

### Working with llm
- Training MUST be done on Google Colab or machine with NVIDIA GPU
- Local development is only for testing pre-trained models
- Model size is ~8GB unquantized, ~2GB with 4-bit quantization
- Not suitable for ESP32 deployment

### Configuration
- Both modules use `.env` files for configuration (located in their respective directories)
- Default values are sensible for most use cases
- Modify `.env` to adjust hyperparameters (epochs, batch size, vocabulary size, etc.)
- See [llm-v2/src/config/settings.py](llm-v2/src/config/settings.py) and [llm/src/config/settings.py](llm/src/config/settings.py) for available options

### Testing
- llm-v2: `python main.py test` runs predefined test cases
- llm: `python main.py test` generates responses for sample utterances
- Both support single inference: `python main.py infer "text here"`

### ESP32 Integration
1. Train model: `cd llm-v2 && python main.py run --model-type simple`
2. Output files for ESP32:
   - `outputs/behavior_model_quantized.tflite` (~633KB)
   - `esp32_behavior_classifier/vocabulary.h` (word index)
   - `esp32_tflite_micro/model_data.h` (model as C array)
3. Use Edge Impulse (recommended) or TensorFlow Lite Micro
4. See [llm-v2/README.md](llm-v2/README.md) for detailed ESP32 integration steps

## Important Notes

- The project is Windows-based (see `.bat` activation scripts), but works on Linux
- Python 3.10 is recommended for llm-v2
- Git working directory is clean - check git status before making changes
- No GPU is required for llm-v2 (runs on any CPU)
- GPU (CUDA) is mandatory for training llm module
- sensor_monitoring is currently on standby - focus is on llm-v2
