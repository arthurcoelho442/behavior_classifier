"""
Script principal para treinar o modelo de detecção de comportamentos perigosos

IMPORTANTE: Requer GPU (Google Colab recomendado)

Uso:
    python main.py train    # Treinar modelo
    python main.py test     # Testar modelo treinado
    python main.py infer "texto"  # Inferência
"""
import sys
import argparse
from pathlib import Path

# Adiciona src ao path
sys.path.insert(0, str(Path(__file__).parent))

# Verificar GPU antes de importar
def check_gpu():
    """Verifica disponibilidade de GPU"""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False

HAS_GPU = check_gpu()

if not HAS_GPU:
    print()
    print("="*70)
    print("AVISO: GPU NAO DETECTADA")
    print("="*70)
    print()
    print("Este script requer GPU NVIDIA com CUDA para TREINAR o modelo.")
    print()
    print("OPCOES DISPONIVEIS:")
    print()
    print("[1] Google Colab (RECOMENDADO - GPU Gratuita)")
    print("    - https://colab.research.google.com")
    print("    - Faca upload do notebook: finetuning2.ipynb")
    print("    - Runtime > Change runtime type > GPU (Tesla T4)")
    print("    - Execute as celulas sequencialmente")
    print()
    print("[2] Usar Modelo Ja Treinado (Para Testes)")
    print("    - Treine no Colab primeiro")
    print("    - Faca download da pasta: outputs/behavior_model_finetuned/")
    print("    - Coloque localmente e execute:")
    print("      python main.py test")
    print('      python main.py infer "texto"')
    print()
    print("[3] Maquina com GPU NVIDIA")
    print("    - Instale CUDA Toolkit")
    print("    - Instale PyTorch com suporte CUDA")
    print()
    print("Ver mais detalhes: README_LOCAL.md")
    print("="*70)
    print()

    # Permitir continuar apenas para comandos test/infer
    if len(sys.argv) > 1 and sys.argv[1] in ['test', 'infer']:
        print("AVISO: Continuando sem GPU (apenas teste/inferencia)...")
        print()
    else:
        print("ABORTADO: Use Google Colab para treinar.")
        print()
        sys.exit(1)

try:
    from src.models import BehaviorDetectionModel
    import matplotlib.pyplot as plt
    from transformers import TrainerCallback
except ImportError as e:
    print(f"❌ ERRO ao importar dependências: {e}")
    print()
    print("Instale as dependências:")
    print("  pip install -r requirements.txt")
    print('  pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"')
    sys.exit(1)
from src.config import (
    MODEL_NAME, MAX_SEQ_LENGTH, LOAD_IN_4BIT,
    BATCH_SIZE, GRADIENT_ACCUMULATION_STEPS,
    WARMUP_STEPS, MAX_TRAINING_STEPS,
    LEARNING_RATE, WEIGHT_DECAY,
    LORA_R, LORA_ALPHA, LORA_DROPOUT,
    DATASET_PATH, OUTPUT_DIR, LOGS_DIR
)


# Métricas de treinamento
losses = []
steps = []


class MetricsCallback(TrainerCallback):
    """Callback para rastrear métricas de treinamento"""
    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs and "loss" in logs:
            losses.append(logs["loss"])
            steps.append(state.global_step)
            print(f"  Step {state.global_step}: Loss = {logs['loss']:.4f}")


def plot_training_loss():
    """Plota a curva de loss"""
    plt.figure(figsize=(10, 5))
    plt.plot(steps, losses, marker='o', linestyle='-', color='#2E86AB')
    plt.xlabel("Steps", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title("Curva de Treinamento - Loss", fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path = LOGS_DIR / "training_loss.png"
    plt.savefig(save_path, dpi=150)
    print(f"\n📊 Gráfico salvo em: {save_path}")
    plt.show()


def train_model():
    """Treina o modelo"""
    print("="*70)
    print("   🤖 TREINAMENTO - DETECÇÃO DE COMPORTAMENTOS PERIGOSOS")
    print("="*70)

    # 1. Inicializar modelo
    print("\n[1/6] 🔧 Inicializando modelo...")
    model = BehaviorDetectionModel(
        model_name=MODEL_NAME,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=LOAD_IN_4BIT
    )

    # 2. Carregar modelo base
    print("\n[2/6] 📥 Carregando modelo base...")
    model.load_model()

    # 3. Testar ANTES do fine-tuning
    print("\n[3/6] 🧪 Testando ANTES do fine-tuning...")
    test_prompt = "<human>: I don't know where i am!\n<bot>:"
    response_before = model.generate_text(test_prompt, max_new_tokens=20)
    print(f"  Prompt: {test_prompt}")
    print(f"  Resposta: {response_before}")

    # 4. Aplicar LoRA
    print("\n[4/6] ⚡ Aplicando LoRA...")
    model.apply_lora(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT)

    # 5. Carregar dataset
    print("\n[5/6] 📚 Carregando dataset...")
    train_dataset = model.load_dataset(DATASET_PATH)

    # 6. Treinar
    print("\n[6/6] 🚀 Iniciando treinamento...")
    print(f"  • Batch size: {BATCH_SIZE}")
    print(f"  • Gradient accumulation: {GRADIENT_ACCUMULATION_STEPS}")
    print(f"  • Max steps: {MAX_TRAINING_STEPS}")
    print(f"  • Learning rate: {LEARNING_RATE}")
    print()

    trainer = model.train(
        train_dataset=train_dataset,
        output_dir=OUTPUT_DIR,
        batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
        warmup_steps=WARMUP_STEPS,
        max_steps=MAX_TRAINING_STEPS,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        callbacks=[MetricsCallback()]
    )

    # Plotar loss
    print("\n📊 Gerando gráfico de loss...")
    plot_training_loss()

    # Testar DEPOIS do fine-tuning
    print("\n🧪 Testando DEPOIS do fine-tuning...")
    response_after = model.generate_text(test_prompt, max_new_tokens=20)
    print(f"  Prompt: {test_prompt}")
    print(f"  Resposta: {response_after}")

    # Salvar modelo
    save_path = OUTPUT_DIR / "behavior_model_finetuned"
    print(f"\n💾 Salvando modelo em: {save_path}")
    model.save_model(save_path)

    print("\n" + "="*70)
    print("   ✅ TREINAMENTO CONCLUÍDO COM SUCESSO!")
    print("="*70)


def test_model():
    """Testa o modelo treinado"""
    print("="*70)
    print("   🧪 TESTE - MODELO DE COMPORTAMENTOS PERIGOSOS")
    print("="*70)

    # Verificar se modelo existe
    model_path = OUTPUT_DIR / "behavior_model_finetuned"

    if not model_path.exists():
        print(f"\n❌ ERRO: Modelo não encontrado em {model_path}")
        print("Execute primeiro: python main.py train")
        return

    # Carregar modelo
    print(f"\n📦 Carregando modelo de: {model_path}")
    model = BehaviorDetectionModel()
    model.load_trained_model(model_path)

    # Prompts de teste
    test_prompts = [
        "I don't know where i am!",
        "I dont know you!",
        "I don't need help, I can go outside alone.",
        "Did I take my medicine already?",
        "Let's have lunch together!",
        "Who are you? Get out!",
        "I don't feel like eating today.",
    ]

    print("\n" + "="*70)
    print("   RESPOSTAS DO MODELO")
    print("="*70 + "\n")

    for i, utterance in enumerate(test_prompts, 1):
        prompt = f"<human>: {utterance}\n<bot>:"
        response = model.generate_text(prompt, max_new_tokens=30)
        bot_response = response.split("<bot>:")[-1].strip()

        print(f"[{i}/{len(test_prompts)}]")
        print(f"👤 Paciente: {utterance}")
        print(f"🤖 Sistema: {bot_response}")
        print("-" * 70 + "\n")

    print("="*70)
    print("   ✅ TESTE CONCLUÍDO")
    print("="*70)


def infer(text: str):
    """Faz inferência com texto fornecido"""
    model_path = OUTPUT_DIR / "behavior_model_finetuned"

    if not model_path.exists():
        print(f"❌ ERRO: Modelo não encontrado. Treine primeiro com: python main.py train")
        return

    print(f"📦 Carregando modelo...")
    model = BehaviorDetectionModel()
    model.load_trained_model(model_path)

    prompt = f"<human>: {text}\n<bot>:"
    response = model.generate_text(prompt, max_new_tokens=30)
    bot_response = response.split("<bot>:")[-1].strip()

    print(f"\n👤 Paciente: {text}")
    print(f"🤖 Sistema: {bot_response}\n")


def main():
    parser = argparse.ArgumentParser(description="LLM Behavior Detection")
    parser.add_argument(
        "command",
        choices=["train", "test", "infer"],
        help="Comando a executar"
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Texto para inferência (usado com comando 'infer')"
    )

    args = parser.parse_args()

    if args.command == "train":
        train_model()
    elif args.command == "test":
        test_model()
    elif args.command == "infer":
        if not args.text:
            print("❌ ERRO: Forneça um texto para inferência")
            print("Uso: python main.py infer \"texto aqui\"")
            sys.exit(1)
        infer(args.text)


if __name__ == "__main__":
    main()
