"""
Modelo OTIMIZADO para ESP32 - batch_size dinâmico
Treinamento direto sem complicações
"""
import os
import sys
from pathlib import Path
import numpy as np

# Configurar ANTES de importar
os.environ["MAX_WORDS"] = "3000"
os.environ["MAX_SEQUENCE_LENGTH"] = "40"
os.environ["EMBEDDING_DIM"] = "32"
os.environ["EPOCHS"] = "10"

sys.path.insert(0, str(Path(__file__).parent))

from src.data_processor import DataProcessor
from src.config import DATASET_PATH, OUTPUTS_DIR
import tensorflow as tf

print("="*70)
print("   MODELO ESP32 OPTIMIZADO")
print("="*70)

# 1. Preparar dados
processor = DataProcessor()
texts, labels = processor.load_and_process_dataset(DATASET_PATH)
X = processor.create_sequences(texts)
y = np.array(labels)

print(f"\nDados: {X.shape}")
print(f"Classes: {np.bincount(y)}")

# 2. Criar modelo com batch_size DINAMICO
print("\n" + "="*70)
print("   CONSTRUINDO MODELO")
print("="*70)

# Usar Input layer com batch_size=None (dinâmico)
inputs = tf.keras.Input(shape=(40,), dtype=tf.float32, name='input')

x = tf.keras.layers.Embedding(
    input_dim=3000,
    output_dim=32,
    name='embedding'
)(inputs)

x = tf.keras.layers.Flatten(name='flatten')(x)
x = tf.keras.layers.Dense(16, activation='relu', name='dense1')(x)
outputs = tf.keras.layers.Dense(3, activation='softmax', name='output')(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# 3. Treinar
print("\n" + "="*70)
print("   TREINANDO")
print("="*70)

history = model.fit(
    X, y,
    epochs=10,
    batch_size=32,
    validation_split=0.2,
    verbose=1
)

# 4. Salvar
keras_path = OUTPUTS_DIR / "behavior_model_esp32.h5"
model.save(keras_path)
print(f"\nModelo salvo: {keras_path}")

# 5. Converter para TFLite - FORMA MAIS SIMPLES POSSIVEL
print("\n" + "="*70)
print("   CONVERTENDO PARA TFLITE")
print("="*70)

# Abordagem 1: Converter diretamente sem otimizações
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []

# Tentar converter
try:
    tflite_model = converter.convert()
    print("Conversao direta funcionou!")
except Exception as e:
    print(f"Erro na conversao direta: {e}")
    print("\nTentando com SavedModel...")

    # Abordagem 2: Salvar como SavedModel primeiro
    saved_model_dir = OUTPUTS_DIR / "temp_saved_model"
    model.save(saved_model_dir, save_format='tf')

    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = []
    tflite_model = converter.convert()

    print("Conversao via SavedModel funcionou!")

tflite_path = OUTPUTS_DIR / "behavior_model_esp32.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"TFLite salvo: {tflite_path}")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")

# 6. Exportar para ESP32
print("\n" + "="*70)
print("   EXPORTANDO PARA ESP32")
print("="*70)

output_path = Path("behavior_classifier") / "model_data.h"

with open(output_path, 'w') as f:
    f.write("// MODELO ESP32 OPTIMIZADO\n")
    f.write(f"// Tamanho: {len(tflite_model)} bytes\n\n")
    f.write("#ifndef MODEL_DATA_H\n")
    f.write("#define MODEL_DATA_H\n\n")
    f.write("alignas(8) const unsigned char g_model[] = {\n")

    for i, byte in enumerate(tflite_model):
        f.write(f"0x{byte:02x}, ")
        if (i + 1) % 12 == 0:
            f.write("\n")

    f.write("\n};\n\n")
    f.write(f"const unsigned int g_model_len = {len(tflite_model)};\n\n")
    f.write("#endif\n")

print(f"Header salvo: {output_path}")
print(f"\nCONCLUIDO!")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")
