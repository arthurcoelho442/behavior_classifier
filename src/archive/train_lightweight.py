"""
Script para treinar modelo LEVE e SIMPLES para ESP32
Reduz vocabulário e dimensões para modelo menor
"""
import os
import sys
from pathlib import Path

# Definir variáveis de ambiente ANTES de importar src
os.environ["MAX_WORDS"] = "3000"  # Reduzir de 5000
os.environ["MAX_SEQUENCE_LENGTH"] = "40"  # Reduzir de 50
os.environ["EMBEDDING_DIM"] = "32"  # Reduzir de 64
os.environ["EPOCHS"] = "15"  # Menos épocas

# Adiciona src ao path
sys.path.insert(0, str(Path(__file__).parent))

import numpy as np
from src.data_processor import DataProcessor
from src.models import BehaviorClassifier
from src.config import (
    DATASET_PATH, PROCESSED_DATA_DIR, OUTPUTS_DIR,
    MAX_WORDS, MAX_SEQUENCE_LENGTH, EMBEDDING_DIM,
    BATCH_SIZE, EPOCHS, CLASS_NAMES
)

print("="*70)
print("   TREINAMENTO MODELO LEVE - ESP32")
print("="*70)
print(f"\nConfiguração:")
print(f"  Vocabulário: {MAX_WORDS} palavras (vs 5000 original)")
print(f"  Sequência: {MAX_SEQUENCE_LENGTH} tokens (vs 50 original)")
print(f"  Embedding: {EMBEDDING_DIM}D (vs 64D original)")
print(f"  Épocas: {EPOCHS}")
print(f"  Arquitetura: SIMPLE (Dense apenas, sem LSTM/GRU)")

# 1. Preparar dados
print("\n" + "="*70)
print("   [1/4] PREPARANDO DADOS")
print("="*70)

processor = DataProcessor()
texts, labels = processor.load_and_process_dataset(DATASET_PATH)

print(f"\nDataset carregado: {len(texts)} exemplos")
print(f"Distribuição: {np.bincount(labels)}")

# Criar sequências
X = processor.create_sequences(texts)
y = np.array(labels)

print(f"\nSequências criadas: shape={X.shape}")
# Tokenizer é criado dentro de create_sequences
if hasattr(processor, 'tokenizer') and processor.tokenizer:
    print(f"Vocabulário real: {len(processor.tokenizer.word_index)} palavras")

# Salvar dados processados
processor.save_processed_data(X, y)

# 2. Treinar modelo SIMPLE
print("\n" + "="*70)
print("   [2/4] TREINANDO MODELO")
print("="*70)

classifier = BehaviorClassifier()

# Usar arquitetura SIMPLE (sem LSTM)
print("\nConstruindo modelo SIMPLE...")
classifier.build_model(model_type="simple")

print("\nTreinando...")
history = classifier.train(X, y, epochs=EPOCHS, batch_size=BATCH_SIZE)

# Salvar modelo Keras
keras_path = OUTPUTS_DIR / "behavior_model_light.h5"
classifier.model.save(keras_path)
print(f"\nModelo Keras salvo: {keras_path}")

# 3. Converter para TFLite FLOAT32
print("\n" + "="*70)
print("   [3/4] CONVERTENDO PARA TFLITE FLOAT32")
print("="*70)

import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(classifier.model)
converter.optimizations = []  # SEM quantização - manter FLOAT32

tflite_model = converter.convert()

tflite_path = OUTPUTS_DIR / "behavior_model_light.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"\nModelo TFLite salvo: {tflite_path}")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")

# 4. Exportar para header C
print("\n" + "="*70)
print("   [4/4] EXPORTANDO PARA ESP32")
print("="*70)

output_path = Path("behavior_classifier") / "model_data.h"

with open(output_path, 'w') as f:
    f.write("// ARQUIVO GERADO AUTOMATICAMENTE\n")
    f.write("// Modelo TFLite FLOAT32 LEVE\n")
    f.write(f"// Tamanho: {len(tflite_model)} bytes\n")
    f.write(f"// Vocabulário: {MAX_WORDS} palavras\n")
    f.write(f"// Embedding: {EMBEDDING_DIM}D\n\n")
    f.write("#ifndef MODEL_DATA_H\n")
    f.write("#define MODEL_DATA_H\n\n")

    # Alinhamento para performance
    f.write("alignas(8) const unsigned char g_model[] = {\n")

    # Escrever bytes em hex
    for i, byte in enumerate(tflite_model):
        f.write(f"0x{byte:02x}, ")
        if (i + 1) % 12 == 0:
            f.write("\n")

    f.write("\n};\n\n")
    f.write(f"const unsigned int g_model_len = {len(tflite_model)};\n\n")
    f.write("#endif // MODEL_DATA_H\n")

print(f"\nHeader C salvo: {output_path}")

# Exportar vocabulário também
print("\nExportando vocabulário...")
vocab_path = Path("behavior_classifier") / "vocabulary.h"

with open(vocab_path, 'w') as f:
    f.write("// VOCABULARIO GERADO AUTOMATICAMENTE\n")
    f.write("// Para uso com modelo leve\n\n")
    f.write("#ifndef VOCABULARY_H\n")
    f.write("#define VOCABULARY_H\n\n")

    # Obter vocabulário do tokenizer
    word_index = processor.tokenizer.word_index
    vocab_size = min(len(word_index) + 1, MAX_WORDS)

    # Criar array invertido (índice -> palavra)
    index_to_word = [""] * vocab_size
    for word, idx in word_index.items():
        if idx < vocab_size:
            index_to_word[idx] = word

    # Escrever
    f.write(f"inline const int VOCAB_SIZE = {vocab_size};\n\n")
    f.write("inline const char* vocabulary[] = {\n")

    for i, word in enumerate(index_to_word):
        f.write(f'  "{word}"')
        if i < len(index_to_word) - 1:
            f.write(',')
        f.write(f'  // {i}\n')

    f.write("};\n\n")
    f.write("#endif // VOCABULARY_H\n")

print(f"Vocabulário salvo: {vocab_path}")
print(f"Tamanho: {vocab_size} palavras")

# Estatísticas finais
print("\n" + "="*70)
print("   CONCLUÍDO!")
print("="*70)
print(f"\nArquivo ESP32: {output_path}")
print(f"Tamanho modelo: {len(tflite_model)/1024:.1f} KB")
print(f"Vocabulário: {vocab_size} palavras")
print(f"\nPróximos passos:")
print("  1. Compile behavior_classifier.ino")
print("  2. Upload para ESP32")
print("  3. Teste no Serial Monitor")
print("\nSe der erro de operação faltando, avise!")
