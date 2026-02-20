"""
Modelo MINIMALISTA para ESP32 - Evitar SELECT operations
Usa Flatten ao invés de GlobalAveragePooling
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
from src.config import DATASET_PATH, PROCESSED_DATA_DIR, OUTPUTS_DIR
import tensorflow as tf
from tensorflow import keras

print("="*70)
print("   MODELO MINIMALISTA - ESP32")
print("   Embedding -> Flatten -> Dense -> Softmax")
print("="*70)

# 1. Preparar dados
processor = DataProcessor()
texts, labels = processor.load_and_process_dataset(DATASET_PATH)
X = processor.create_sequences(texts)
y = np.array(labels)
processor.save_processed_data(X, y)

print(f"\nDados: {X.shape}")
print(f"Classes: {np.bincount(y)}")

# 2. Criar modelo MINIMALISTA
print("\n" + "="*70)
print("   CONSTRUINDO MODELO")
print("="*70)

model = keras.Sequential([
    # Embedding
    keras.layers.Embedding(
        input_dim=3000,  # Vocabulário
        output_dim=32,   # Dimensão
        input_length=40,
        name='embedding'
    ),

    # Flatten ao invés de GlobalAveragePooling
    keras.layers.Flatten(name='flatten'),

    # Dense simples
    keras.layers.Dense(16, activation='relu', name='dense1'),

    # Output
    keras.layers.Dense(3, activation='softmax', name='output')
])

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
keras_path = OUTPUTS_DIR / "behavior_model_minimal.h5"
model.save(keras_path)
print(f"\nModelo salvo: {keras_path}")

# 5. Converter para TFLite FLOAT32
print("\n" + "="*70)
print("   CONVERTENDO PARA TFLITE")
print("="*70)

# Criar função concreta com input shape fixo
@tf.function(input_signature=[tf.TensorSpec(shape=[1, 40], dtype=tf.float32)])
def model_predict(x):
    return model(x, training=False)

# Converter usando função concreta
converter = tf.lite.TFLiteConverter.from_concrete_functions([model_predict.get_concrete_function()])
converter.optimizations = []  # SEM quantização

tflite_model = converter.convert()

tflite_path = OUTPUTS_DIR / "behavior_model_minimal.tflite"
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
    f.write("// MODELO MINIMALISTA - Flatten ao invés de Pooling\n")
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
print(f"\nEste modelo usa APENAS:")
print("  - Embedding")
print("  - Flatten (sem pooling!)")
print("  - Dense + ReLU")
print("  - Dense + Softmax")
