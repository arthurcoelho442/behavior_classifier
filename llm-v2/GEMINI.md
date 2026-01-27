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
*   **Output:** Generates `.tflite` files and C++ headers in `outputs/` and ESP32 folders.

### 2. Embedded Inference (ESP32 Side)
Two implementation options are provided:

*   **Edge Impulse Style (`esp32_behavior_classifier/`)**: Uses Edge Impulse SDK for inference.
*   **Standard TFLite Micro (`esp32_tflite_micro/`)**: Uses standard `TensorFlowLite_ESP32` library. Uses `model_data.h` (C array) and `vocabulary.h`.

## Key Files & Directories

| Path | Description |
| :--- | :--- |
| `main.py` | **Primary CLI**. Orchestrates preparation, training, conversion, testing, and C++ export. |
| `requirements.txt` | Python dependencies. |
| `esp32_tflite_micro/` | **New!** Pure TFLite Micro implementation for Arduino/PlatformIO. |
| `esp32_behavior_classifier/` | Edge Impulse compatible implementation. |
| `outputs/` | Trained models (`.keras`, `.tflite`). |

## Development Workflows

### Setup
```bash
pip install -r requirements.txt
```

### Full Pipeline (Recommended)
Executes: Prepare -> Train -> Convert -> Test -> Export to ESP32
```bash
python main.py run --model-type simple
```

### Individual Steps
*   **Export Vocab & Model:** `python main.py export_vocab` (Updates `.h` files in ESP32 folders).
*   **Single Inference:** `python main.py infer "I don't know where I am"`

## Deployment on ESP32
1.  Run `python main.py run`.
2.  The files `model_data.h` and `vocabulary.h` will be updated in `esp32_tflite_micro/`.
3.  Open the `.ino` in Arduino IDE, install `TensorFlowLite_ESP32` library, and flash.

## Conventions
*   **Automated Sync:** Never edit `vocabulary.h` or `model_data.h` manually. Use the Python scripts to regenerate them.
*   **Model Constraints:** Target is <1MB quantized for ESP32 compatibility.