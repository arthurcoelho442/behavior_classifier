"""
Re-exporta modelo com batch_size=1 para ESP32
"""
import tensorflow as tf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.config import OUTPUTS_DIR

print("="*70)
print("   CORRIGINDO BATCH SIZE PARA ESP32")
print("="*70)

# Carregar modelo Keras
keras_path = OUTPUTS_DIR / "behavior_model_ultra_simple.h5"
print(f"\nCarregando modelo: {keras_path}")
model = tf.keras.models.load_model(keras_path)

print(f"Input shape original: {model.input_shape}")
print(f"Output shape original: {model.output_shape}")

# Criar novo modelo com batch_size=1
print("\nReconstruindo modelo com batch_size=1...")

# Usar Functional API com input shape definido
inputs = tf.keras.Input(shape=(40,), batch_size=1, dtype=tf.float32)

# Recriar camadas
x = tf.keras.layers.Embedding(
    input_dim=3000,
    output_dim=32,
    name='embedding'
)(inputs)

x = tf.keras.layers.GlobalAveragePooling1D(name='pooling')(x)
x = tf.keras.layers.Dense(16, activation='relu', name='dense1')(x)
outputs = tf.keras.layers.Dense(3, activation='softmax', name='output')(x)

new_model = tf.keras.Model(inputs=inputs, outputs=outputs)

# Copiar pesos do modelo original
new_model.set_weights(model.get_weights())

# Compilar
new_model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print(f"Novo input shape: {new_model.input_shape}")
print(f"Novo output shape: {new_model.output_shape}")

# Converter para TFLite com batch_size=1
print("\nConvertendo para TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(new_model)
converter.optimizations = []  # SEM quantização - FLOAT32

tflite_model = converter.convert()

# Salvar
tflite_path = OUTPUTS_DIR / "behavior_model_ultra_simple.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"\nModelo TFLite salvo: {tflite_path}")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")

# Exportar para ESP32
print("\n" + "="*70)
print("   EXPORTANDO PARA ESP32")
print("="*70)

output_path = Path("behavior_classifier") / "model_data.h"

with open(output_path, 'w') as f:
    f.write("// MODELO ULTRA SIMPLES - SEM SELECT_V2\n")
    f.write(f"// Tamanho: {len(tflite_model)} bytes\n")
    f.write("// Batch size: 1 (para ESP32)\n\n")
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
print(f"\nAgora o modelo tem batch_size=1 e pode ser testado no ESP32!")
