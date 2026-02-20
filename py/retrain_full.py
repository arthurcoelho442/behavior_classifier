"""
Pipeline completo - arquitetura GlobalAveragePooling
Posição-independente: 'fever' em qualquer posição → WARNING

ESP32: texto → índices → embedding lookup → MÉDIA dos vetores (32 floats) → TFLite
TFLite: 32 floats → Dense(16, relu) → Dense(3, softmax)
"""
import os
import sys
import re
from pathlib import Path
import numpy as np

os.environ["MAX_WORDS"] = "3000"
os.environ["MAX_SEQUENCE_LENGTH"] = "40"
os.environ["EMBEDDING_DIM"] = "32"
os.environ["EPOCHS"] = "15"

sys.path.insert(0, str(Path(__file__).parent))

from data_processor import DataProcessor
from config import OUTPUTS_DIR
import tensorflow as tf

DATASET_PATH = Path(__file__).parent.parent / "outputs" / "data" / "augmented_dataset.json"
EMBED_DIM = 32
MAX_SEQ = 40

print("="*70)
print("   RETREINAMENTO - GlobalAveragePooling (posicao-independente)")
print(f"   Dataset: {DATASET_PATH}")
print("="*70)

# 1. Preparar dados
processor = DataProcessor()
texts, labels = processor.load_and_process_dataset(DATASET_PATH)
X = processor.create_sequences(texts)
y = np.array(labels)

vocab_size = len(processor.word_index) + 1
print(f"\nVocabulario: {vocab_size} palavras")
counts = np.bincount(y)
print(f"Classes: {counts} (safe={counts[0]}, warning={counts[1]}, critical={counts[2]})")

# Pesos de classe para compensar desbalanceamento
max_count = float(counts.max())
class_weight = {i: max_count / counts[i] for i in range(len(counts))}
print(f"Class weights: {class_weight}")

# 2. Criar modelo com GlobalAveragePooling1D
print("\n" + "="*70)
print("   CONSTRUINDO MODELO - GlobalAveragePooling")
print("="*70)

inputs = tf.keras.Input(shape=(MAX_SEQ,), dtype=tf.float32, name='input')
x = tf.keras.layers.Embedding(input_dim=vocab_size, output_dim=EMBED_DIM, name='embedding',
                              mask_zero=True)(inputs)  # mask_zero: GAP ignora padding (indice 0)
x = tf.keras.layers.GlobalAveragePooling1D(name='avg_pool')(x)  # (batch, 32) - posicao-independente!
x = tf.keras.layers.Dense(16, activation='relu', name='dense1')(x)
outputs = tf.keras.layers.Dense(3, activation='softmax', name='output')(x)

model = tf.keras.Model(inputs=inputs, outputs=outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])
model.summary()

# 3. Treinar
print("\n" + "="*70)
print("   TREINANDO")
print("="*70)

model.fit(X, y, epochs=15, batch_size=32, validation_split=0.2,
          class_weight=class_weight, verbose=1)

# 4. Salvar keras
keras_path = OUTPUTS_DIR / "behavior_model_esp32.h5"
model.save(keras_path)
print(f"\nModelo salvo: {keras_path}")

# 5. Exportar vocabulary.h
print("\n" + "="*70)
print("   EXPORTANDO vocabulary.h")
print("="*70)

vocab_list = [""] * vocab_size
for word, idx in processor.word_index.items():
    if idx < vocab_size:
        vocab_list[idx] = word

def write_vocab_header(output_path):
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write("// VOCABULARIO GERADO AUTOMATICAMENTE\n")
        f.write(f"// {vocab_size} palavras (sem pontuacao embutida)\n\n")
        f.write("#ifndef VOCABULARY_H\n")
        f.write("#define VOCABULARY_H\n\n")
        f.write(f"inline const int VOCAB_SIZE = {vocab_size};\n\n")
        f.write("inline const char* vocabulary[] = {\n")
        for i, word in enumerate(vocab_list):
            clean_word = word.replace('"', '\\"')
            f.write(f'  "{clean_word}",  // {i}\n')
        f.write("};\n\n")
        f.write("#endif  // VOCABULARY_H\n")

write_vocab_header(Path("behavior_classifier") / "vocabulary.h")
print(f"vocabulary.h salvo ({vocab_size} palavras)")

# 6. Exportar pesos
print("\n" + "="*70)
print("   EXPORTANDO MODELO TFLITE (input=32 floats)")
print("="*70)

weights = model.get_weights()
embedding_weights = weights[0]   # (vocab_size, 32)
dense1_weights    = weights[1]   # (32, 16) - input é média, não flatten!
dense1_bias       = weights[2]   # (16,)
dense2_weights    = weights[3]   # (16, 3)
dense2_bias       = weights[4]   # (3,)

print(f"Embedding: {embedding_weights.shape}")
print(f"Dense1 W: {dense1_weights.shape}  <- input é 32 floats (media do embedding)")

# Criar modelo TFLite: input=32 floats (já é a média)
inp = tf.keras.Input(batch_shape=(1, EMBED_DIM), dtype=tf.float32, name='avg_emb')
x2 = tf.keras.layers.Dense(16, activation='relu', name='dense1')(inp)
out2 = tf.keras.layers.Dense(3, activation='softmax', name='output')(x2)
model_dense = tf.keras.Model(inputs=inp, outputs=out2)
model_dense.get_layer('dense1').set_weights([dense1_weights, dense1_bias])
model_dense.get_layer('output').set_weights([dense2_weights, dense2_bias])

# Converter para TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model_dense)
converter.optimizations = []
tflite_model = converter.convert()

# Verificar operações
interp = tf.lite.Interpreter(model_content=tflite_model)
interp.allocate_tensors()
print("\nOperacoes no TFLite:")
for i, op in enumerate(interp._get_ops_details()):
    print(f"  [{i}] {op['op_name']}")

# Salvar TFLite
tflite_path = OUTPUTS_DIR / "behavior_model_dense_only.tflite"
with open(tflite_path, 'wb') as f:
    f.write(tflite_model)

# Salvar model_data.h
model_header = Path("behavior_classifier") / "model_data.h"
with open(model_header, 'w') as f:
    f.write("// MODELO DENSE-ONLY - Input: 32 floats (media do embedding)\n")
    f.write("// GlobalAveragePooling feito no ESP32 manualmente\n")
    f.write(f"// Tamanho: {len(tflite_model)} bytes\n\n")
    f.write("#ifndef MODEL_DATA_H\n#define MODEL_DATA_H\n\n")
    f.write("alignas(8) const unsigned char g_model[] = {\n")
    for i, byte in enumerate(tflite_model):
        f.write(f"0x{byte:02x}, ")
        if (i+1) % 12 == 0:
            f.write("\n")
    f.write("\n};\n\n")
    f.write(f"const unsigned int g_model_len = {len(tflite_model)};\n\n")
    f.write("#endif\n")

print(f"\nmodel_data.h salvo ({len(tflite_model)/1024:.1f} KB)")

# Salvar embedding_weights.h
emb_header = Path("behavior_classifier") / "embedding_weights.h"
v_size, e_dim = embedding_weights.shape
with open(emb_header, 'w') as f:
    f.write("// EMBEDDING WEIGHTS - Lookup table para ESP32\n")
    f.write(f"// Vocab: {v_size} entradas, Dim: {e_dim}\n")
    f.write("// kEmbeddingDim definido em constants.h\n\n")
    f.write("#ifndef EMBEDDING_WEIGHTS_H\n#define EMBEDDING_WEIGHTS_H\n\n")
    f.write(f"const float embedding_weights[{v_size}][{e_dim}] = {{\n")
    for row in embedding_weights:
        f.write("  {")
        f.write(", ".join(f"{v:.6f}f" for v in row))
        f.write("},\n")
    f.write("};\n\n#endif\n")

print(f"embedding_weights.h salvo ({emb_header.stat().st_size/1024:.1f} KB)")

# 7. Teste rápido com GlobalAveragePooling simulado
print("\n" + "="*70)
print("   TESTE RAPIDO - GlobalAveragePooling simulado")
print("="*70)

interp2 = tf.lite.Interpreter(model_path=str(tflite_path))
interp2.allocate_tensors()
inp_d = interp2.get_input_details()
out_d = interp2.get_output_details()

def normalize(text):
    text = text.lower()
    text = re.sub(r"[^\w\s']", ' ', text)
    return text.strip()

classes = ['SAFE', 'WARNING', 'CRITICAL']

test_phrases = [
    ("I feel good today", 'SAFE'),
    ("Good morning", 'SAFE'),
    ("The weather is nice today", 'SAFE'),
    ("I have a fever", 'WARNING'),
    ("I am sad and lonely", 'WARNING'),
    ("I am feeling sick", 'WARNING'),
    ("I have a headache", 'WARNING'),
    ("I feel dizzy", 'WARNING'),
    ("I forgot my keys", 'WARNING'),
    ("I don't know where I am", 'CRITICAL'),
    ("Help I am lost", 'CRITICAL'),
    ("Get out of my house", 'CRITICAL'),
    ("I'm feeling good", 'SAFE'),
    ("I feel confused today", 'WARNING'),
]

correct = 0
for phrase, expected in test_phrases:
    words = normalize(phrase).split()

    # GlobalAveragePooling: media dos embeddings (posicao-independente)
    emb_vectors = []
    for word in words[:MAX_SEQ]:
        idx = processor.word_index.get(word, 0)
        emb_vectors.append(embedding_weights[idx])

    # Média dos vetores de embedding
    if emb_vectors:
        avg_emb = np.mean(emb_vectors, axis=0).astype(np.float32)
    else:
        avg_emb = np.zeros(EMBED_DIM, dtype=np.float32)

    interp2.set_tensor(inp_d[0]['index'], np.array([avg_emb]))
    interp2.invoke()
    probs = interp2.get_tensor(out_d[0]['index'])[0] * 100
    pred = classes[np.argmax(probs)]

    ok = "OK" if pred == expected else "ERROU"
    print(f"  [{ok}] \"{phrase}\" -> {pred} (esperado: {expected})")
    if pred == expected:
        correct += 1

print(f"\nAcuracia: {correct}/{len(test_phrases)} ({100*correct/len(test_phrases):.0f}%)")
print("\nCONCLUIDO!")
