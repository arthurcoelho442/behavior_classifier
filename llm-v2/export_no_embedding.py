"""
Solução definitiva para ESP32:
- Exporta pesos do Embedding como array C separado
- Cria modelo TFLite SEM Embedding (apenas Dense layers)
- ESP32 faz o lookup do Embedding manualmente
- Elimina completamente CAST, LESS, ADD, SELECT, SELECT_V2
"""
import numpy as np
import tensorflow as tf
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.config import OUTPUTS_DIR

print("="*70)
print("   SOLUCAO DEFINITIVA - SEM EMBEDDING NO TFLITE")
print("   ESP32 faz lookup manual do Embedding")
print("   TFLite processa apenas Dense layers")
print("="*70)

# Carregar pesos do modelo treinado
keras_path = OUTPUTS_DIR / "behavior_model_esp32.h5"
model_ref = tf.keras.models.load_model(keras_path)
weights = model_ref.get_weights()

# Extrair pesos de cada camada
embedding_weights = weights[0]   # shape: (3000, 32) - vocab x embed_dim
dense1_weights    = weights[1]   # shape: (1280, 16) - (40*32=1280, 16)
dense1_bias       = weights[2]   # shape: (16,)
dense2_weights    = weights[3]   # shape: (16, 3)
dense2_bias       = weights[4]   # shape: (3,)

print(f"\nPesos extraídos:")
print(f"  Embedding: {embedding_weights.shape}")
print(f"  Dense1 W:  {dense1_weights.shape}")
print(f"  Dense1 b:  {dense1_bias.shape}")
print(f"  Dense2 W:  {dense2_weights.shape}")
print(f"  Dense2 b:  {dense2_bias.shape}")

# ═══════════════════════════════════════════════════════
# 1. CRIAR MODELO SEM EMBEDDING (apenas Dense layers)
# ═══════════════════════════════════════════════════════
print("\n" + "="*70)
print("   CRIANDO MODELO TFLITE (APENAS DENSE LAYERS)")
print("="*70)

# Input: já é o vetor embedded e flattened (1280 floats)
# Embedding de 40 palavras x 32 dimensões = 1280 floats
FLAT_DIM = 40 * 32  # = 1280

inputs = tf.keras.Input(batch_shape=(1, FLAT_DIM), dtype=tf.float32, name='flat_embedding')
x = tf.keras.layers.Dense(16, activation='relu', name='dense1')(inputs)
outputs = tf.keras.layers.Dense(3, activation='softmax', name='output')(x)

model_no_emb = tf.keras.Model(inputs=inputs, outputs=outputs)

# Copiar pesos
model_no_emb.get_layer('dense1').set_weights([dense1_weights, dense1_bias])
model_no_emb.get_layer('output').set_weights([dense2_weights, dense2_bias])

# Testar que os pesos estão corretos
print(f"Input: {model_no_emb.input_shape}")
print(f"Output: {model_no_emb.output_shape}")

# ═══════════════════════════════════════════════════════
# 2. CONVERTER PARA TFLITE
# ═══════════════════════════════════════════════════════
print("\nConvertendo para TFLite...")
converter = tf.lite.TFLiteConverter.from_keras_model(model_no_emb)
converter.optimizations = []

tflite_model = converter.convert()

# Inspecionar operações
print("\n=== OPERACOES NO MODELO ===")
interp = tf.lite.Interpreter(model_content=tflite_model)
interp.allocate_tensors()
for i, op in enumerate(interp._get_ops_details()):
    print(f"  [{i}] {op['op_name']}")

# Salvar
tflite_path = OUTPUTS_DIR / "behavior_model_dense_only.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

print(f"\nTFLite salvo: {tflite_path}")
print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")

# ═══════════════════════════════════════════════════════
# 3. VERIFICAR RESULTADO COM TESTE
# ═══════════════════════════════════════════════════════
print("\nTestando...")

def lookup_embedding(indices, emb_weights):
    """Simula o que o ESP32 vai fazer: lookup do embedding"""
    result = []
    for idx in indices:
        idx = int(idx)
        if 0 <= idx < len(emb_weights):
            result.extend(emb_weights[idx])
        else:
            result.extend([0.0] * emb_weights.shape[1])
    return np.array(result, dtype=np.float32)

interp2 = tf.lite.Interpreter(model_path=str(tflite_path))
interp2.allocate_tensors()
input_d = interp2.get_input_details()
output_d = interp2.get_output_details()

# Teste com sequência zero (padding)
test_indices = np.zeros(40, dtype=np.float32)
test_flat = lookup_embedding(test_indices, embedding_weights)
input_data = np.array([test_flat], dtype=np.float32)

interp2.set_tensor(input_d[0]['index'], input_data)
interp2.invoke()
out = interp2.get_tensor(output_d[0]['index'])
print(f"  Teste com zeros: {out[0]} -> classe {np.argmax(out[0])}")

# ═══════════════════════════════════════════════════════
# 4. EXPORTAR model_data.h (modelo Dense apenas)
# ═══════════════════════════════════════════════════════
print("\n" + "="*70)
print("   EXPORTANDO model_data.h")
print("="*70)

output_path = Path("behavior_classifier") / "model_data.h"
with open(output_path, 'w') as f:
    f.write("// MODELO SEM EMBEDDING - APENAS DENSE LAYERS\n")
    f.write("// Sem CAST, LESS, ADD, SELECT, SELECT_V2!\n")
    f.write(f"// Input: {FLAT_DIM} floats (40 words x 32 dims)\n")
    f.write(f"// Output: 3 classes (SAFE, WARNING, CRITICAL)\n")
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

# ═══════════════════════════════════════════════════════
# 5. EXPORTAR embedding_weights.h (lookup table para ESP32)
# ═══════════════════════════════════════════════════════
print("\n" + "="*70)
print("   EXPORTANDO embedding_weights.h")
print("="*70)

emb_path = Path("behavior_classifier") / "embedding_weights.h"
vocab_size, embed_dim = embedding_weights.shape

with open(emb_path, 'w') as f:
    f.write("// EMBEDDING WEIGHTS - Lookup table para ESP32\n")
    f.write(f"// Vocab: {vocab_size} entradas, Dim: {embed_dim}\n")
    f.write("// kEmbeddingDim definido em constants.h\n\n")
    f.write("#ifndef EMBEDDING_WEIGHTS_H\n")
    f.write("#define EMBEDDING_WEIGHTS_H\n\n")
    f.write(f"const float embedding_weights[{vocab_size}][{embed_dim}] = {{\n")

    for i, row in enumerate(embedding_weights):
        f.write("  {")
        f.write(", ".join(f"{v:.6f}f" for v in row))
        f.write("},\n")

    f.write("};\n\n")
    f.write("#endif\n")

print(f"Embedding weights salvo: {emb_path}")
print(f"Tamanho: {emb_path.stat().st_size/1024:.1f} KB")

print(f"\n{'='*70}")
print("   CONCLUIDO!")
print(f"{'='*70}")
print(f"\nArquivos exportados:")
print(f"  - behavior_classifier/model_data.h        ({len(tflite_model)/1024:.1f} KB)")
print(f"  - behavior_classifier/embedding_weights.h  ({emb_path.stat().st_size/1024:.1f} KB)")
print(f"\nOperacoes no modelo TFLite:")
for i, op in enumerate(interp._get_ops_details()):
    print(f"  [{i}] {op['op_name']}")
print(f"\nAgora o ESP32 faz o lookup do Embedding manualmente")
print(f"e passa apenas o vetor flat para o TFLite!")
