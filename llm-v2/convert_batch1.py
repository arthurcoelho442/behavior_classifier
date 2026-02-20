"""
Converte modelo com batch_size=1 FIXO para eliminar SELECT_V2
O TFLite adiciona CAST/LESS/ADD/SELECT_V2 para gerenciar batch dinamico.
Fixar batch=1 elimina essas operacoes.
"""
import numpy as np
import tensorflow as tf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.config import OUTPUTS_DIR

print("="*70)
print("   CONVERTER COM BATCH_SIZE=1 FIXO")
print("   Elimina: CAST, LESS, ADD, SELECT_V2")
print("="*70)

# Carregar pesos do modelo treinado
keras_path = OUTPUTS_DIR / "behavior_model_esp32.h5"
model_ref = tf.keras.models.load_model(keras_path)
weights = model_ref.get_weights()

print(f"Pesos carregados do modelo: {keras_path}")
for i, w in enumerate(weights):
    print(f"  Layer {i}: shape={w.shape}")

# Criar modelo com batch_size=1 FIXO
print("\nCriando modelo com batch_size=1 fixo...")
inputs = tf.keras.Input(batch_shape=(1, 40), dtype=tf.float32, name='input')

x = tf.keras.layers.Embedding(
    input_dim=3000,
    output_dim=32,
    name='embedding'
)(inputs)

x = tf.keras.layers.Flatten(name='flatten')(x)
x = tf.keras.layers.Dense(16, activation='relu', name='dense1')(x)
outputs = tf.keras.layers.Dense(3, activation='softmax', name='output')(x)

model_fixed = tf.keras.Model(inputs=inputs, outputs=outputs)
model_fixed.set_weights(weights)

print(f"Input shape: {model_fixed.input_shape}")
print(f"Output shape: {model_fixed.output_shape}")

# Verificar que os pesos estao corretos
test_input = np.zeros((1, 40), dtype=np.float32)
test_output = model_fixed(test_input, training=False)
print(f"\nTeste de inferencia: {test_output.numpy()}")

# Converter para TFLite
print("\nConvertendo para TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model_fixed)
converter.optimizations = []

tflite_model = converter.convert()

# Inspecionar operacoes
print("\n=== OPERACOES NO MODELO CONVERTIDO ===")
interp = tf.lite.Interpreter(model_content=tflite_model)
interp.allocate_tensors()
for i, op in enumerate(interp._get_ops_details()):
    print(f"  [{i}] {op['op_name']}")

# Salvar
tflite_path = OUTPUTS_DIR / "behavior_model_batch1.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"\nTFLite salvo: {tflite_path}")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")

# Exportar para ESP32
print("\n" + "="*70)
print("   EXPORTANDO PARA ESP32")
print("="*70)

output_path = Path("behavior_classifier") / "model_data.h"

with open(output_path, 'w') as f:
    f.write("// MODELO COM BATCH_SIZE=1 FIXO\n")
    f.write("// Sem CAST, LESS, ADD, SELECT_V2!\n")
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
print(f"\nCONCLUIDO! Tamanho: {len(tflite_model)/1024:.1f} KB")
