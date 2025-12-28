"""
Configurações do projeto carregadas do arquivo .env
"""
import os
from pathlib import Path
from dotenv import load_dotenv

# Carrega variáveis de ambiente
load_dotenv()

# Diretórios base
BASE_DIR = Path(__file__).resolve().parent.parent.parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
OUTPUT_DIR = BASE_DIR / "outputs"

# Criar diretórios se não existirem
LOGS_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)

# ===== Configurações do Modelo =====
MODEL_NAME = os.getenv("MODEL_NAME", "unsloth/llama-3-8b-bnb-4bit")
MAX_SEQ_LENGTH = int(os.getenv("MAX_SEQ_LENGTH", "2048"))
LOAD_IN_4BIT = os.getenv("LOAD_IN_4BIT", "True").lower() == "true"

# ===== Configurações de Treinamento =====
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "2"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "4"))
WARMUP_STEPS = int(os.getenv("WARMUP_STEPS", "10"))
MAX_TRAINING_STEPS = int(os.getenv("MAX_TRAINING_STEPS", "60"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "2e-4"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.01"))

# ===== Configurações LoRA =====
LORA_R = int(os.getenv("LORA_R", "16"))
LORA_ALPHA = int(os.getenv("LORA_ALPHA", "16"))
LORA_DROPOUT = float(os.getenv("LORA_DROPOUT", "0"))

# ===== Caminhos =====
DATASET_PATH = BASE_DIR / os.getenv("DATASET_PATH", "data/dangerous_behavior_dataset_large.json")

# ===== Logging =====
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
ENABLE_WANDB = os.getenv("ENABLE_WANDB", "False").lower() == "true"

# ===== Módulos LoRA =====
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
