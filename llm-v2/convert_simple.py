"""
Reconverte modelo MINIMAL sem usar concrete functions
Para evitar operações SELECT
"""
import tensorflow as tf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.config import OUTPUTS_DIR

print("="*70)
print("   RECONVERTENDO MODELO PARA TFLITE")
print("   Abordagem SIMPLES - sem concrete functions")
print("="*70)

# Carregar modelo Keras
keras_path = OUTPUTS_DIR / "behavior_model_minimal.h5"
print(f"\nCarregando: {keras_path}")
model = tf.keras.models.load_model(keras_path)

print(f"Input shape: {model.input_shape}")
print(f"Output shape: {model.output_shape}")

# Converter DIRETAMENTE - sem concrete functions
print("\nConvertendo para TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = []  # SEM quantização
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]

# Desabilitar otimizações experimentais que podem criar SELECT
converter.experimental_new_converter = False

tflite_model = converter.convert()

# Salvar
tflite_path = OUTPUTS_DIR / "behavior_model_minimal.tflite"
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
    f.write("// MODELO MINIMAL - Conversao SIMPLES\n")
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
