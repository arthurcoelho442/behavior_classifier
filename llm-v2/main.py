"""
Script principal para LLM-v2 (TensorFlow/CPU)

Modelo pequeno otimizado para ESP32 usando TensorFlow Lite

Uso:
    python main.py run        # Executa pipeline completo (prepare -> train -> convert -> test)
    python main.py prepare    # Preparar dataset
    python main.py train      # Treinar modelo (CPU)
    python main.py convert    # Converter para TFLite + quantizar
    python main.py test       # Testar modelo
    python main.py infer "texto"  # Inferência individual
"""
import sys
import argparse
import numpy as np
from pathlib import Path
from datetime import datetime

# Adiciona src ao path
sys.path.insert(0, str(Path(__file__).parent))

from src.data_processor import DataProcessor
from src.models import BehaviorClassifier
from src.config import (
    DATASET_PATH, PROCESSED_DATA_DIR,
    MAX_WORDS, BATCH_SIZE, EPOCHS,
    OUTPUTS_DIR, CLASS_NAMES
)

# Diretório para logs
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)


class TeeOutput:
    """Classe para duplicar output para console e arquivo"""
    def __init__(self, file_path):
        self.terminal = sys.stdout
        self.log = open(file_path, 'w', encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)

    def flush(self):
        self.terminal.flush()
        self.log.flush()

    def close(self):
        self.log.close()
        sys.stdout = self.terminal


def prepare_data():
    """Prepara dataset (converte para classificação)"""
    print("="*70)
    print("   PREPARACAO DE DADOS")
    print("="*70)

    processor = DataProcessor()

    # Carregar e processar
    texts, labels = processor.load_and_process_dataset(DATASET_PATH)

    # Criar sequências
    print("\nCriando sequencias de palavras...")
    X = processor.create_sequences(texts)
    y = np.array(labels)

    # Salvar
    print("\nSalvando dados processados...")
    processor.save_processed_data(X, y)

    print("\n" + "="*70)
    print("   PREPARACAO CONCLUIDA!")
    print("="*70)
    print(f"\nProximo passo: python main.py train")


def train_model(model_type: str = "lstm"):
    """
    Treina modelo de classificação

    Args:
        model_type: 'lstm', 'gru', ou 'simple'
    """
    print("="*70)
    print("   TREINAMENTO - TENSORFLOW (CPU)")
    print("="*70)

    # Carregar dados processados
    data_path = PROCESSED_DATA_DIR / "full_data.npz"
    if not data_path.exists():
        print(f"\nERRO: Dados nao encontrados em {data_path}")
        print("Execute primeiro: python main.py prepare")
        return

    print(f"\nCarregando dados de: {data_path}")
    data = np.load(data_path)
    X = data['X']
    y = data['y']

    print(f"  Shape X: {X.shape}")
    print(f"  Shape y: {y.shape}")

    # Criar modelo
    classifier = BehaviorClassifier(vocab_size=MAX_WORDS + 1)
    classifier.build_model(model_type=model_type)

    # Treinar
    history = classifier.train(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE)

    # Salvar modelo
    model_path = OUTPUTS_DIR / "behavior_model.keras"
    classifier.save_model(model_path)

    print("\n" + "="*70)
    print("   TREINAMENTO CONCLUIDO!")
    print("="*70)
    print(f"\nModelo salvo em: {model_path}")
    print(f"\nProximo passo: python main.py convert")


def export_vocab():
    """Exporta vocabulario para C++ header file (vocabulary.h)"""
    print("="*70)
    print("   EXPORTACAO DE VOCABULARIO PARA C++")
    print("="*70)

    import pickle

    word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"
    output_path = Path("esp32_behavior_classifier") / "vocabulary.h"

    if not word_index_path.exists():
        print(f"\nERRO: Vocabulario nao encontrado em {word_index_path}")
        print("Execute primeiro: python main.py prepare")
        return

    print(f"Lendo: {word_index_path}")
    with open(word_index_path, 'rb') as f:
        word_index = pickle.load(f)

    # Inverter word_index (word -> index) para lista ordenada por indice
    # O indice 0 é reservado para padding
    vocab_size = len(word_index) + 1
    vocab_list = [""] * vocab_size
    
    # word_index começa do 1 normalmente
    for word, idx in word_index.items():
        if idx < vocab_size:
            vocab_list[idx] = word

    # Limitar ao tamanho configurado se necessario
    if vocab_size > MAX_WORDS + 1:
        print(f"Aviso: Limitando vocabulario de {vocab_size} para {MAX_WORDS + 1}")
        vocab_list = vocab_list[:MAX_WORDS + 1]
        vocab_size = len(vocab_list)

    print(f"Gerando header com {vocab_size} palavras...")

    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("// ARQUIVO GERADO AUTOMATICAMENTE POR main.py export_vocab\n")
        f.write("// NAO EDITE MANUALMENTE\n\n")
        f.write("#ifndef VOCABULARY_H\n")
        f.write("#define VOCABULARY_H\n\n")

        # Use 'inline' to allow multiple inclusions (C++17)
        f.write(f"// Using inline to allow multiple inclusions (C++17)\n")
        f.write(f"inline const int VOCAB_SIZE = {vocab_size};\n\n")

        f.write("inline const char* vocabulary[] = {\n")
        for i, word in enumerate(vocab_list):
            # Escapar aspas duplas se houver
            clean_word = word.replace('"', '\\"')
            f.write(f'    "{clean_word}",  // {i}\n')
        f.write("};\n\n")

        f.write("#endif // VOCABULARY_H\n")

    print("\n" + "="*70)
    print("   EXPORTACAO CONCLUIDA!")
    print("="*70)
    print(f"\nArquivo salvo em: {output_path}")
    print("Agora voce pode incluir 'vocabulary.h' no seu codigo Arduino.")

    # Exportar tambem para a pasta TFLite Micro
    output_path_tflm = Path("esp32_tflite_micro") / "vocabulary.h"
    if output_path_tflm.parent.exists():
        with open(output_path_tflm, 'w', encoding='utf-8') as f:
            f.write("// ARQUIVO GERADO AUTOMATICAMENTE POR main.py export_vocab\n")
            f.write("// NAO EDITE MANUALMENTE\n\n")
            f.write("#ifndef VOCABULARY_H\n")
            f.write("#define VOCABULARY_H\n\n")
            f.write(f"// Using inline to allow multiple inclusions (C++17)\n")
            f.write(f"inline const int VOCAB_SIZE = {vocab_size};\n\n")
            f.write("inline const char* vocabulary[] = {\n")
            for i, word in enumerate(vocab_list):
                clean_word = word.replace('"', '\\"')
                f.write(f'    "{clean_word}",  // {i}\n')
            f.write("};\n\n")
            f.write("#endif // VOCABULARY_H\n")
        print(f"Arquivo salvo tambem em: {output_path_tflm}")

    # Exportar tambem para behavior_classifier
    output_path_bc = Path("behavior_classifier") / "vocabulary.h"
    if output_path_bc.parent.exists():
        with open(output_path_bc, 'w', encoding='utf-8') as f:
            f.write("// ARQUIVO GERADO AUTOMATICAMENTE POR main.py export_vocab\n")
            f.write("// NAO EDITE MANUALMENTE\n\n")
            f.write("#ifndef VOCABULARY_H\n")
            f.write("#define VOCABULARY_H\n\n")
            f.write(f"// Using inline to allow multiple inclusions (C++17)\n")
            f.write(f"inline const int VOCAB_SIZE = {vocab_size};\n\n")
            f.write("inline const char* vocabulary[] = {\n")
            for i, word in enumerate(vocab_list):
                clean_word = word.replace('"', '\\"')
                f.write(f'    "{clean_word}",  // {i}\n')
            f.write("};\n\n")
            f.write("#endif // VOCABULARY_H\n")
        print(f"Arquivo salvo tambem em: {output_path_bc}")


def export_model_header():
    """Converte .tflite para array C (model_data.h) para TFLite Micro"""
    print("="*70)
    print("   EXPORTACAO DE MODELO (C ARRAY)")
    print("="*70)

    tflite_path = OUTPUTS_DIR / "behavior_model_quantized.tflite"
    output_path = Path("esp32_tflite_micro") / "model_data.h"

    if not tflite_path.exists():
        print(f"ERRO: Modelo nao encontrado em {tflite_path}")
        print("Execute: python main.py convert")
        return

    if not output_path.parent.exists():
        output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Lendo: {tflite_path}")
    with open(tflite_path, 'rb') as f:
        data = f.read()

    print(f"Gerando header C com {len(data)} bytes...")
    
    with open(output_path, 'w') as f:
        f.write("// ARQUIVO GERADO AUTOMATICAMENTE POR main.py export_model_header\n")
        f.write(f"// Origem: {tflite_path.name}\n")
        f.write(f"// Tamanho: {len(data)} bytes\n\n")
        f.write("#ifndef MODEL_DATA_H\n")
        f.write("#define MODEL_DATA_H\n\n")
        f.write(f"const unsigned int g_model_len = {len(data)};\n")
        f.write("const unsigned char g_model[] = {\n")
        
        # Escrever bytes em hex
        for i, byte in enumerate(data):
            f.write(f"0x{byte:02x}, ")
            if (i + 1) % 12 == 0:
                f.write("\n")
        
        f.write("\n};\n\n")
        f.write("#endif // MODEL_DATA_H\n")

    print(f"Arquivo salvo em: {output_path}")


def convert_to_tflite():
    """Converte modelo para TFLite e quantiza"""
    print("="*70)
    print("   CONVERSAO PARA TFLITE")
    print("="*70)

    # Carregar modelo Keras
    model_path = OUTPUTS_DIR / "behavior_model.keras"
    if not model_path.exists():
        print(f"\nERRO: Modelo nao encontrado em {model_path}")
        print("Execute primeiro: python main.py train")
        return

    print(f"\nCarregando modelo de: {model_path}")
    classifier = BehaviorClassifier()
    classifier.load_model(model_path)

    # Carregar dados para calibração (necessário para quantização INT8)
    data_path = PROCESSED_DATA_DIR / "full_data.npz"
    representative_data = None

    if data_path.exists():
        print(f"Carregando dados para calibracao: {data_path}")
        data = np.load(data_path)
        X = data['X']
        # Usar amostra pequena para calibração (100 exemplos)
        representative_data = X[:100]
        print(f"  Usando {len(representative_data)} exemplos para calibracao")
    else:
        print(f"AVISO: Dados nao encontrados em {data_path}")
        print("  Usando dynamic range quantization (menor compressao)")

    # Converter sem quantização
    print("\n[1/2] Convertendo para TFLite (FLOAT32)...")
    classifier.convert_to_tflite(quantize=False)

    # Converter com quantização INT8
    print("\n[2/2] Convertendo para TFLite (INT8 quantizado)...")
    classifier.convert_to_tflite(quantize=True, representative_data=representative_data)

    print("\n" + "="*70)
    print("   CONVERSAO CONCLUIDA!")
    print("="*70)
    print(f"\nModelos TFLite salvos em: {OUTPUTS_DIR}")
    print(f"  - behavior_model.tflite (FLOAT32)")
    print(f"  - behavior_model_quantized.tflite (INT8)")
    print(f"\nProximo passo: python main.py test")


def test_model():
    """Testa modelo treinado"""
    print("="*70)
    print("   TESTE DO MODELO")
    print("="*70)

    # Carregar modelo
    model_path = OUTPUTS_DIR / "behavior_model.keras"
    word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"

    if not model_path.exists():
        print(f"\nERRO: Modelo nao encontrado. Execute: python main.py train")
        return

    if not word_index_path.exists():
        print(f"\nERRO: Vocabulario nao encontrado. Execute: python main.py prepare")
        return

    print(f"\nCarregando modelo de: {model_path}")
    classifier = BehaviorClassifier()
    classifier.load_model(model_path)
    classifier.load_word_index(word_index_path)

    # Frases de teste
    test_texts = [
        "I don't know where I am!",
        "Who are you? Get out!",
        "Did I take my medicine already?",
        "I can go outside alone.",
        "Let's have lunch together!",
        "I forgot where I put my keys.",
        "I don't want to eat today.",
        "Help me, I'm lost!",
        "Good morning, how are you?",
        "I need to take my pills again.",
    ]

    print("\n" + "="*70)
    print("   RESULTADOS")
    print("="*70 + "\n")

    for i, text in enumerate(test_texts, 1):
        predicted_class, probas = classifier.predict_text(text)

        # Formatação
        prob_safe = probas[0] * 100
        prob_warning = probas[1] * 100
        prob_critical = probas[2] * 100

        # Emoji baseado na classe
        emoji = {
            'safe': '[OK]',
            'warning': '[!]',
            'critical': '[!!!]'
        }[predicted_class]

        print(f"[{i}/{len(test_texts)}] {emoji} {predicted_class.upper()}")
        print(f"  Texto: \"{text}\"")
        print(f"  Probabilidades:")
        print(f"    Safe:     {prob_safe:5.1f}%")
        print(f"    Warning:  {prob_warning:5.1f}%")
        print(f"    Critical: {prob_critical:5.1f}%")
        print("-" * 70 + "\n")

    print("="*70)
    print("   TESTE CONCLUIDO")
    print("="*70)


def infer(text: str):
    """Inferência individual"""
    model_path = OUTPUTS_DIR / "behavior_model.keras"
    word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"

    if not model_path.exists():
        print("ERRO: Modelo nao encontrado. Execute: python main.py train")
        return

    if not word_index_path.exists():
        print("ERRO: Vocabulario nao encontrado. Execute: python main.py prepare")
        return

    # Carregar modelo
    classifier = BehaviorClassifier()
    classifier.load_model(model_path)
    classifier.load_word_index(word_index_path)

    # Predição
    predicted_class, probas = classifier.predict_text(text)

    # Exibir resultado
    print(f"\nTexto: \"{text}\"")
    print(f"\nClasse predita: {predicted_class.upper()}")
    print(f"Probabilidades:")
    for i, class_name in enumerate(CLASS_NAMES):
        print(f"  {class_name:8s}: {probas[i]*100:5.1f}%")
    print()


def run_full_pipeline(model_type: str = "simple"):
    """
    Executa pipeline completo: prepare -> train -> convert -> test
    Salva todos os logs em arquivos .txt
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = LOGS_DIR / f"pipeline_run_{timestamp}.txt"

    # Redirecionar output para arquivo
    tee = TeeOutput(log_file)
    sys.stdout = tee

    try:
        print("="*70)
        print("   PIPELINE COMPLETO - LLM-v2")
        print("="*70)
        print(f"\nIniciado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Log salvo em: {log_file}")
        print("\n")

        # Etapa 1: Prepare
        print("\n" + "="*70)
        print("   ETAPA 1/4: PREPARACAO DE DADOS")
        print("="*70 + "\n")
        prepare_data()

        # Etapa 2: Train
        print("\n\n" + "="*70)
        print("   ETAPA 2/4: TREINAMENTO")
        print("="*70 + "\n")
        train_model(model_type=model_type)

        # Etapa 3: Convert
        print("\n\n" + "="*70)
        print("   ETAPA 3/4: CONVERSAO PARA TFLITE")
        print("="*70 + "\n")
        convert_to_tflite()

        # Etapa 4/4: Test
        print("\n\n" + "="*70)
        print("   ETAPA 4/5: TESTE DO MODELO")
        print("="*70 + "\n")
        test_model()

        # Etapa 5/5: Export Vocab & Model
        print("\n\n" + "="*70)
        print("   ETAPA 5/5: EXPORTACAO DE ARQUIVOS PARA ESP32")
        print("="*70 + "\n")
        export_vocab()
        export_model_header()

        # Resumo final
        print("\n\n" + "="*70)
        print("   PIPELINE COMPLETO - FINALIZADO COM SUCESSO!")
        print("="*70)
        print(f"\nFinalizado em: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"\nLog completo salvo em: {log_file}")
        print(f"\nArquivos gerados:")
        print(f"  - {PROCESSED_DATA_DIR}/full_data.npz")
        print(f"  - {PROCESSED_DATA_DIR}/word_index.pkl")
        print(f"  - {OUTPUTS_DIR}/behavior_model.keras")
        print(f"  - {OUTPUTS_DIR}/behavior_model.tflite")
        print(f"  - {OUTPUTS_DIR}/behavior_model_quantized.tflite")
        print(f"  - esp32_behavior_classifier/vocabulary.h")
        print(f"  - {log_file}")
        print("\n" + "="*70)

    except Exception as e:
        print(f"\n\nERRO NO PIPELINE: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Restaurar stdout
        tee.close()
        print(f"\n\nLog completo salvo em: {log_file}")


def main():
    parser = argparse.ArgumentParser(
        description="LLM-v2: Classificacao de comportamentos (TensorFlow/CPU)"
    )
    parser.add_argument(
        "command",
        choices=["run", "prepare", "train", "convert", "test", "infer", "export_vocab"],
        help="Comando a executar"
    )
    parser.add_argument(
        "text",
        nargs="?",
        help="Texto para inferencia (usado com 'infer')"
    )
    parser.add_argument(
        "--model-type",
        choices=["lstm", "gru", "simple"],
        default="simple",
        help="Tipo de modelo (default: simple - mais leve para ESP32)"
    )

    args = parser.parse_args()

    if args.command == "run":
        run_full_pipeline(model_type=args.model_type)
    elif args.command == "prepare":
        prepare_data()
    elif args.command == "train":
        train_model(model_type=args.model_type)
    elif args.command == "convert":
        convert_to_tflite()
    elif args.command == "export_vocab":
        export_vocab()
        export_model_header()
    elif args.command == "test":
        test_model()
    elif args.command == "infer":
        if not args.text:
            print("ERRO: Forneca um texto para inferencia")
            print("Uso: python main.py infer \"texto aqui\"")
            sys.exit(1)
        infer(args.text)


if __name__ == "__main__":
    main()
