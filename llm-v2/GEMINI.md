# Gemini Context: LLM-v2 (Behavior Classifier for ESP32)

## Project Overview
**LLM-v2** is a behavior classification system designed to detect dangerous situations for dementia patients. Unlike traditional Large Language Models (LLMs), this project focuses on a lightweight, efficient classifier (<5MB) optimized for running on microcontrollers like the **ESP32** using **TensorFlow Lite**.

**Key Features:**
*   **Target Hardware:** ESP32 (CPU-based inference).
*   **No GPU Required:** Training and inference run efficiently on standard CPUs.
*   **Privacy:** On-device classification capability (after Speech-to-Text).
*   **Classes:** `Safe` (0), `Warning` (1), `Critical` (2).

## Architecture

### 1. Python Pipeline (PC Side)
The Python environment handles data preparation, model training, and conversion to TensorFlow Lite.

*   **Entry Point:** `main.py` (CLI for all tasks).
*   **Data Processing:** `src/data_processor.py` converts text to numerical sequences.
*   **Model:** `src/models/behavior_classifier.py` defines Keras models (Simple, GRU, LSTM).
*   **Output:** Generates `.tflite` files (Float32 and Int8 Quantized) in `outputs/`.

### 2. Embedded Inference (ESP32 Side)
The `esp32_behavior_classifier/` directory contains the C++ code for the microcontroller.

*   **Framework:** Arduino + Edge Impulse SDK / TensorFlow Lite Micro.
*   **Input:** Sequence of 50 integers (word indices from a fixed vocabulary).
*   **Process:** Speech -> Text (assumed external/cloud) -> Tokenization -> TFLite Model -> Classification.

## Key Files & Directories

| Path | Description |
| :--- | :--- |
| `main.py` | **Primary CLI**. Orchestrates preparation, training, conversion, and testing. |
| `requirements.txt` | Python dependencies (TensorFlow, NumPy, Scikit-learn). |
| `src/config/settings.py` | Configuration (Vocab size=1100, Max Seq Length=50, etc.). |
| `src/models/` | Keras model definitions. |
| `data/` | JSON datasets and processed `.npz` files. |
| `outputs/` | Artifacts: `.keras` models, `.tflite` files (deploy these to ESP32). |
| `esp32_behavior_classifier/` | Arduino sketch (`.ino`) for the ESP32 implementation. |

## Development Workflows

### Setup
```bash
pip install -r requirements.txt
```

### Full Pipeline (Recommended)
Executes: Prepare Data -> Train -> Convert to TFLite -> Test
```bash
python main.py run --model-type simple
```
*Note: `--model-type simple` is preferred for ESP32 due to lower RAM usage.*

### Individual Steps
*   **Prepare Data:** `python main.py prepare`
*   **Train Model:** `python main.py train --model-type [simple|gru|lstm]`
*   **Convert to TFLite:** `python main.py convert`
*   **Test Accuracy:** `python main.py test`
*   **Single Inference:** `python main.py infer "I don't know where I am"`

### ESP32 Deployment
1.  Run the pipeline to generate `outputs/behavior_model_quantized.tflite`.
2.  Use **Edge Impulse** or **TFLite Micro** to load this model.
3.  The C++ vocabulary map is located in `esp32_behavior_classifier/esp32_behavior_classifier.ino` (or generated via helper scripts).

## Conventions
*   **Code Style:** Python (PEP 8), C++ (Arduino style).
*   **Model Constraints:** ESP32 has limited RAM (~500KB usually). Keep models small (<1MB quantized).
*   **Safety:** The `Critical` class triggers high-priority alerts.
*   **Logging:** All pipeline runs are logged to `logs/`.
