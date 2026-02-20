"""
Configurações do projeto LLM-v2 (TensorFlow/CPU)
"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Diretórios
BASE_DIR = Path(__file__).parent.parent.parent
INPUT_DIR = BASE_DIR / "input"
OUTPUTS_DIR = BASE_DIR / "outputs"
LOGS_DIR = OUTPUTS_DIR / "logs"
GENERATED_DATA_DIR = OUTPUTS_DIR / "data"

# Dataset
DATASET_PATH_ORIGINAL = INPUT_DIR / "dangerous_behavior_dataset_large.json"
DATASET_PATH = GENERATED_DATA_DIR / "balanced_behavior_dataset.json"
PROCESSED_DATA_DIR = GENERATED_DATA_DIR / "processed"

# Modelo
MAX_WORDS = int(os.getenv("MAX_WORDS", "5000"))  # Vocabulário máximo
MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", "50"))  # Comprimento máximo de sequência
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "64"))  # Dimensão dos embeddings

# Classes
NUM_CLASSES = 3  # 0=safe, 1=warning, 2=critical
CLASS_NAMES = ["safe", "warning", "critical"]

# Treinamento
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
EPOCHS = int(os.getenv("EPOCHS", "20"))
VALIDATION_SPLIT = float(os.getenv("VALIDATION_SPLIT", "0.2"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "0.001"))

# TFLite
TFLITE_MODEL_PATH = OUTPUTS_DIR / "behavior_model.tflite"
TFLITE_QUANTIZED_PATH = OUTPUTS_DIR / "behavior_model_quantized.tflite"

# Criar diretórios
for dir_path in [INPUT_DIR, OUTPUTS_DIR, LOGS_DIR, GENERATED_DATA_DIR, PROCESSED_DATA_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)
