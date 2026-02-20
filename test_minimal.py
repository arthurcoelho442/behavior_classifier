"""
Script para testar modelo MINIMAL com Flatten
"""
import numpy as np
import tensorflow as tf
from pathlib import Path
import re

# Carregar vocabulário do arquivo vocabulary.h
vocab_path = Path("behavior_classifier/vocabulary.h")
vocabulary = {}

print("Carregando vocabulario...")
with open(vocab_path, 'r', encoding='utf-8') as f:
    content = f.read()
    # Extrair palavras do array
    matches = re.findall(r'"([^"]*)"', content)
    for idx, word in enumerate(matches):
        if word:  # Ignorar strings vazias
            vocabulary[word] = idx

print(f"Vocabulario carregado: {len(vocabulary)} palavras")

# Carregar modelo MINIMAL
tflite_path = Path('outputs/behavior_model_minimal.tflite')
interpreter = tf.lite.Interpreter(model_path=str(tflite_path))
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print(f"\nModelo MINIMAL carregado!")
print(f"Input shape: {input_details[0]['shape']}")
print(f"Input type: {input_details[0]['dtype']}")
print(f"Output shape: {output_details[0]['shape']}")
print(f"Output type: {output_details[0]['dtype']}")
print(f"Tamanho arquivo: {tflite_path.stat().st_size/1024:.1f} KB")

def text_to_sequence(text, max_len=40):
    """Converte texto em sequência de índices"""
    # Normalizar texto
    text = text.lower()
    # Remover pontuação
    text = re.sub(r'[^\w\s]', '', text)
    # Dividir em palavras
    words = text.split()

    # Converter para índices
    sequence = []
    for word in words:
        if word in vocabulary:
            sequence.append(vocabulary[word])

    # Padding
    if len(sequence) < max_len:
        sequence += [0] * (max_len - len(sequence))
    else:
        sequence = sequence[:max_len]

    return np.array(sequence, dtype=np.float32)

# Frases de teste
frases = [
    "Good morning",
    "I forgot my keys",
    "I don't know where I am",
    "Hello how are you",
    "I want to go home but I don't remember the address",
    "The weather is nice today",
    "Help I'm lost and scared",
    "I feel confused",
    "What day is it",
]

classes = ['SAFE', 'WARNING', 'CRITICAL']

print('\n' + '='*70)
print('   TESTE MODELO MINIMAL (458KB)')
print('   Embedding -> Flatten -> Dense -> Softmax')
print('='*70)

for frase in frases:
    # Converter texto em sequência
    seq = text_to_sequence(frase, max_len=40)
    input_data = np.array([seq], dtype=np.float32)

    # Inferência
    interpreter.set_tensor(input_details[0]['index'], input_data)
    interpreter.invoke()
    output_data = interpreter.get_tensor(output_details[0]['index'])

    # Resultado
    probs = output_data[0] * 100
    pred_class = np.argmax(probs)

    # Determinar marcador
    if pred_class == 0:
        marker = "[OK]"
    elif pred_class == 1:
        marker = "[!]"
    else:
        marker = "[!!!]"

    print(f'\n{marker} "{frase}"')
    print(f'    SAFE:     {probs[0]:6.2f}%')
    print(f'    WARNING:  {probs[1]:6.2f}%')
    print(f'    CRITICAL: {probs[2]:6.2f}%')
    print(f'    >> {classes[pred_class]}')

print('\n' + '='*70)
print('\nModelo testado com sucesso!')
print('\nSe os resultados estao corretos:')
print('  1. Compile behavior_classifier.ino no Arduino IDE')
print('  2. Upload para ESP32')
print('  3. Abra Serial Monitor (115200 baud)')
print('  4. Digite as frases acima')
print('\nEste modelo usa Flatten - sem operacoes SELECT!')
