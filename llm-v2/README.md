# LLM-v2: Documentação Completa

Classificador de comportamentos para detecção de situações perigosas em pacientes com demência.
Otimizado para ESP32 usando TensorFlow Lite.

---

## Índice

1. [Visão Geral](#1-visão-geral)
2. [Início Rápido](#2-início-rápido)
3. [Uso Detalhado](#3-uso-detalhado)
4. [Arquitetura](#4-arquitetura)
5. [Integração ESP32](#5-integração-esp32)
6. [Troubleshooting](#6-troubleshooting)
7. [Referências](#7-referências)

---

# 1. Visão Geral

## Diferenças vs LLM Original

| Característica | LLM (original) | LLM-v2 (este) |
|----------------|----------------|---------------|
| **Framework** | Unsloth + Llama-3-8B | TensorFlow/Keras |
| **Tamanho** | ~8GB | **<5MB** |
| **GPU** | Obrigatório (CUDA) | **Não precisa** |
| **Tipo** | LLM generativo | Classificador |
| **Output** | Texto gerado | Classes (safe/warning/critical) |
| **ESP32** | Impossível | Viável (TFLite) |

## Vantagens

- **Roda em CPU** - Não precisa de GPU
- **Modelo pequeno** - ~1-5MB (vs 8GB do Llama)
- **Rápido** - Inferência em milissegundos
- **TensorFlow Lite** - Pronto para ESP32
- **Quantização INT8** - Otimizado para microcontroladores

## Estrutura de Arquivos

```
llm-v2/
├── main.py                  # Script principal
├── src/
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py      # Configurações
│   ├── models/
│   │   ├── __init__.py
│   │   └── behavior_classifier.py  # Modelo TensorFlow
│   └── data_processor.py    # Processamento de dados
├── data/
│   ├── dangerous_behavior_dataset_large.json  # Dataset original
│   ├── balanced_behavior_dataset.json         # Dataset balanceado
│   └── processed/           # Dados processados (.npz)
├── outputs/                 # Modelos treinados
│   ├── behavior_model.keras
│   ├── behavior_model.tflite
│   └── behavior_model_quantized.tflite
├── logs/                    # Logs de execução (.txt)
├── requirements.txt
├── .env
└── DOCUMENTACAO.md          # Este arquivo
```

---

# 2. Início Rápido

## Em 5 minutos

### 1. Instalar dependências

```bash
py -3.10 -m venv .venv
```

Para distribuições linux

```
source .\.venv\bin\activate
```

Outras
```
.\.venv\Scripts\activate.bat
```

```bash
cd llm-v2
pip install --upgrade pip
pip install -r requirements.txt
```

**Nota:** Não precisa de GPU! Roda em CPU.

### 2. Executar pipeline completo

```bash
python main.py run
```

Isso executa automaticamente:
- Preparar dados
- Treinar modelo
- Converter para TFLite
- Testar modelo
- Salvar logs em `logs/pipeline_run_*.txt`

### 3. Testar uma frase específica

```bash
python main.py infer "I don't know where I am"
```

## Comandos Úteis

```bash
# Ver ajuda
python main.py --help

# Treinar com LSTM (mais preciso, mais pesado)
python main.py train --model-type lstm

# Treinar com GRU (meio-termo)
python main.py train --model-type gru

# Treinar com Simple (mais leve - padrão)
python main.py train --model-type simple

# Inferência individual
python main.py infer "Did I take my medicine?"
```

## Para ESP32

Use o arquivo gerado:
```
outputs/behavior_model_quantized.tflite
```

**Tamanho:** ~500KB-2MB (depende do modelo)

---

# 3. Uso Detalhado

## Pipeline Completo (Recomendado)

Execute tudo de uma vez (prepare → train → convert → test):

```bash
python main.py run
```

**O que faz:**
- Prepara o dataset
- Treina o modelo (com modelo `simple` otimizado para ESP32)
- Converte para TFLite + quantiza
- Testa o modelo
- **Salva todos os logs em `logs/pipeline_run_YYYYMMDD_HHMMSS.txt`**

**Opções:**
```bash
# Usar modelo LSTM (maior precisão, arquivo maior)
python main.py run --model-type lstm

# Usar modelo GRU (meio-termo)
python main.py run --model-type gru

# Usar modelo simple (padrão - mais leve para ESP32)
python main.py run --model-type simple
```

---

## Comandos Individuais

Se preferir executar etapas separadamente:

### 1. Preparar Dataset

Converte o dataset original (formato LLM) para classificação:

```bash
python main.py prepare
```

**O que faz:**
- Lê `balanced_behavior_dataset.json`
- Extrai falas do paciente (`<human>:`)
- Usa labels do dataset (safe/warning/critical)
- Cria vocabulário (top 10000 palavras)
- Converte textos em sequências numéricas
- Salva em `data/processed/full_data.npz`

### 2. Treinar Modelo

Treina modelo de classificação **(CPU only - sem GPU)**:

```bash
# Modelo simples (padrão - mais leve)
python main.py train --model-type simple

# Modelo LSTM (melhor precisão)
python main.py train --model-type lstm

# Modelo GRU (alternativo)
python main.py train --model-type gru
```

**Tipos de modelo:**

| Tipo | Arquitetura | Tamanho | Precisão |
|------|-------------|---------|----------|
| `lstm` | Embedding → LSTM(64) → Dense | ~2-3MB | Alta |
| `gru` | Embedding → GRU(48) → Dense | ~1.5-2MB | Média-Alta |
| `simple` | Embedding → MaxPool → Dense | **<1MB** | Média |

### 3. Converter para TFLite

Converte modelo para ESP32:

```bash
python main.py convert
```

**Gera 2 arquivos:**
- `behavior_model.tflite` - FLOAT32 (~2-5MB)
- `behavior_model_quantized.tflite` - **INT8 quantizado** (~500KB-2MB)

### 4. Testar Modelo

Testa modelo com frases de exemplo:

```bash
python main.py test
```

**Exemplo de saída:**
```
[1/10] [!!!] CRITICAL
  Texto: "Who are you? Get out!"
  Probabilidades:
    Safe:       0.0%
    Warning:    0.0%
    Critical: 100.0%
```

### 5. Inferência Individual

Classifica uma frase específica:

```bash
python main.py infer "I don't know where I am"
```

---

## Configuração (.env)

```bash
# Vocabulário
MAX_WORDS=10000             # Tamanho do vocabulário
MAX_SEQUENCE_LENGTH=50      # Comprimento máximo de sequência
EMBEDDING_DIM=64            # Dimensão dos embeddings

# Treinamento
BATCH_SIZE=32
EPOCHS=20
VALIDATION_SPLIT=0.2
LEARNING_RATE=0.001
```

---

## Classes e Categorização

O modelo classifica em 3 categorias:

### CRITICAL (2) - Crítico/Perigo
- Desorientação severa: "don't know where", "where am i", "lost"
- Paranoia/agressão: "who are you", "get out", "stranger", "thief"
- Risco de medicação: "take medicine again", "already took", "overdose"
- Risco de fuga: "go outside alone", "leave", "run away"

### WARNING (1) - Aviso/Atenção
- Esquecimento: "forgot", "don't remember", "confused"
- Medicação: "medicine", "take pills", "medication"
- Desconforto: "feel sick", "pain"
- Recusa: "don't want", "scared", "worried"

### SAFE (0) - Seguro
- Conversas normais, cumprimentos, atividades diárias

---

# 4. Arquitetura

## Visão Geral do Pipeline

```
Dataset Original (LLM format)
        ↓
[DataProcessor] → Classifica em 3 categorias
        ↓
Sequências numéricas + Labels
        ↓
[BehaviorClassifier] → Treina modelo TensorFlow
        ↓
Modelo Keras (.keras)
        ↓
[Converter] → TensorFlow Lite + Quantização
        ↓
Modelo TFLite (.tflite)
        ↓
ESP32 (TFLite Micro ou Edge Impulse)
```

---

## Fluxo de Dados

### 1. Preparação (prepare)

```python
# Input: data/balanced_behavior_dataset.json
{
    "text": "<human>: I don't know where I am!\n<bot>: ...",
    "metadata": {"label": "critical", "category": "dangerous"}
}

# ↓ DataProcessor.extract_human_utterance()
"I don't know where I am!"

# ↓ Usa label do dataset
Label: 2 (critical)

# ↓ DataProcessor.create_sequences()
Sequence: [1, 523, 89, 234, 12, 56, 0, 0, ...]  # 50 ints

# Output: data/processed/full_data.npz
X: (num_samples, 50) - sequências
y: (num_samples,) - labels
```

### 2. Treinamento (train)

```python
# Input: data/processed/full_data.npz

# ↓ BehaviorClassifier.build_model()
model = Sequential([
    Embedding(vocab_size, 64),
    GlobalMaxPooling1D(),
    Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
    Dropout(0.5),
    Dense(16, activation='relu', kernel_regularizer=l2(0.01)),
    Dropout(0.3),
    Dense(3, activation='softmax')
])

# ↓ BehaviorClassifier.train()
history = model.fit(X, y, epochs=20, validation_split=0.2, class_weight=...)

# Output: outputs/behavior_model.keras
```

### 3. Conversão (convert)

```python
# Input: outputs/behavior_model.keras

# ↓ BehaviorClassifier.convert_to_tflite(quantize=False)
# Output: outputs/behavior_model.tflite (~2.5MB)

# ↓ BehaviorClassifier.convert_to_tflite(quantize=True)
# Output: outputs/behavior_model_quantized.tflite (~633KB)
```

### 4. Inferência (test / infer)

```python
# Input: "I don't know where I am"

# ↓ text_to_sequence()
words = ["i", "don't", "know", "where", "i", "am"]
indices = [45, 1, 2, 3, 45, 67]
padded = [45, 1, 2, 3, 45, 67, 0, 0, ...]  # 50 ints

# ↓ predict_proba()
probabilities = [0.00, 1.00, 0.00]  # [safe, warning, critical]

# ↓ predict_text()
class: "warning"
confidence: 100%
```

---

## Modelo Neural Network

### Arquitetura Simple (Padrão - Mais Leve)

```
Input: [50] (sequência de índices de palavras)
   ↓
Embedding Layer (64 dim)
   ↓
GlobalMaxPooling1D
   ↓
Dense(32, relu) + L2 regularization
   ↓
Dropout(0.5)
   ↓
Dense(16, relu) + L2 regularization
   ↓
Dropout(0.3)
   ↓
Dense(3, softmax)
   ↓
Output: [3] (probabilidades)
```

**Total de parâmetros:** ~640k
**Tamanho (float32):** ~2.5MB
**Tamanho (int8 quantizado):** ~633KB

---

## Performance

### Métricas de Treinamento (Dataset V2)

| Métrica | Valor |
|---------|-------|
| Train Accuracy | 99.9% |
| Val Accuracy | 100% |
| Train Loss | 0.013 |
| Val Loss | 0.007 |
| Test Accuracy | ~80% |

### Velocidade

| Plataforma | Tempo de inferência |
|------------|---------------------|
| CPU (i7) | <5ms |
| ESP32 | 10-50ms |
| ESP32-S3 | 5-20ms |

### Tamanho

| Modelo | Float32 | INT8 Quantizado |
|--------|---------|-----------------|
| LSTM | 2-3MB | 500KB-1MB |
| GRU | 1.5-2MB | 400KB-800KB |
| Simple | ~2.5MB | **~633KB** |

---

# 5. Integração ESP32

## Pré-requisitos

### Hardware
- **ESP32-S3** (recomendado - tem 512KB PSRAM)
- ou **ESP32** (funciona, mas com modelo mais limitado)
- Microfone I2S (INMP441 ou similar)
- Conexão WiFi (para Speech-to-Text)

### Software
- Modelo treinado: `outputs/behavior_model_quantized.tflite`
- PlatformIO ou Arduino IDE
- TensorFlow Lite Micro ou Edge Impulse

---

## Opção 1: Edge Impulse (Recomendado - Mais Fácil)

**Vantagens:**
- Interface visual
- Código C++ gerado automaticamente
- Suporte oficial para ESP32
- Fácil de usar

**Passos:**

1. **Criar conta:** https://www.edgeimpulse.com/

2. **Criar projeto:**
   - New Project → "Behavior Detection"
   - Target: ESP32

3. **Upload do modelo:**
   - Dashboard → "Impulse design" → "Import model"
   - Upload: `behavior_model_quantized.tflite`
   - Input: Float32[50] (sequência de 50 palavras)
   - Output: 3 classes (safe, warning, critical)

4. **Deploy para ESP32:**
   - Deployment → ESP32
   - Download biblioteca C++
   - Integrar no seu projeto Arduino/PlatformIO

5. **Código exemplo:**
```cpp
#include <edge-impulse-sdk.h>

ei_impulse_result_t result;

// Preparar input (sequência de 50 ints)
float features[50] = { ... };

// Executar inferência
run_classifier(&features[0], &result, false);

// Obter resultado
int predicted_class = result.classification[0].label;
float confidence = result.classification[0].value;

if (predicted_class == 2) {  // Critical
    // Enviar alerta
}
```

---

## Opção 2: TensorFlow Lite Micro (Manual)

**Vantagens:**
- Controle total
- Sem dependências externas
- Código otimizado

**Passos:**

1. **Instalar TFLite Micro:**
```bash
# PlatformIO
platformio lib install "TensorFlowLite_ESP32"

# Arduino IDE
Library Manager → "TensorFlowLite_ESP32"
```

2. **Converter modelo para array C:**
```bash
# Windows (Python)
python -c "
import pathlib
data = pathlib.Path('outputs/behavior_model_quantized.tflite').read_bytes()
print('const unsigned char model_data[] = {' + ','.join(f'0x{b:02x}' for b in data) + '};')
print(f'const int model_data_len = {len(data)};')
" > model.h
```

3. **Código ESP32:**
```cpp
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "model.h"

constexpr int kTensorArenaSize = 10 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

const tflite::Model* model = tflite::GetModel(model_data);

tflite::MicroMutableOpResolver<5> resolver;
resolver.AddFullyConnected();
resolver.AddSoftmax();
// ...

tflite::MicroInterpreter interpreter(model, resolver, tensor_arena, kTensorArenaSize);
interpreter.AllocateTensors();

// Preencher input
TfLiteTensor* input = interpreter.input(0);
for (int i = 0; i < 50; i++) {
    input->data.int8[i] = my_sequence[i];
}

// Executar inferência
interpreter.Invoke();

// Obter resultado
TfLiteTensor* output = interpreter.output(0);
int predicted_class = argmax(output->data.f, 3);
```

---

## Pipeline Completo ESP32

```
[1] Microfone I2S
    ↓
[2] Captura de áudio (PDM/I2S)
    ↓
[3] Speech-to-Text (Google API via WiFi)
    ↓
[4] Texto → Sequência de palavras
    ↓
[5] Modelo TFLite (inferência local)
    ↓
[6] Classificação (safe/warning/critical)
    ↓
[7] Alerta (WiFi/MQTT/BLE)
```

---

## Otimizações para ESP32

### 1. Reduzir Uso de RAM

**Problema:** ESP32 tem ~520KB RAM

**Soluções:**
- Usar modelo `simple` (menor)
- Reduzir `MAX_SEQUENCE_LENGTH=30`
- Reduzir `EMBEDDING_DIM=32`

```bash
# Editar llm-v2/.env
MAX_WORDS=3000
MAX_SEQUENCE_LENGTH=30
EMBEDDING_DIM=32

# Re-treinar
python main.py run --model-type simple
```

### 2. Vocabulário Embarcado

Exportar vocabulário para C++:

```python
import pickle

with open('data/processed/word_index.pkl', 'rb') as f:
    word_index = pickle.load(f)

print("std::map<String, int> word_index = {")
for word, idx in list(word_index.items())[:1000]:
    print(f'    {{"{word}", {idx}}},')
print("};")
```

---

# 6. Troubleshooting

## Problema 1: Modelo classifica tudo errado

### Sintomas:
- "Good morning" → CRITICAL
- "I don't know where I am" → SAFE
- Acurácia < 50%

### Causa:
Dataset original tinha apenas exemplos "dangerous". Modelo aprendia padrões errados.

### Solução:
Usar dataset balanceado com exemplos variados:
```bash
python create_balanced_dataset_v2.py
python main.py run
```

---

## Problema 2: Vocabulário muito pequeno

### Sintomas:
- Palavras importantes faltando
- Vocabulário < 500 palavras

### Causa:
Dataset com frases muito repetitivas.

### Solução:
Dataset V2 usa 452 frases SAFE + 200 frases WARNING únicas, resultando em ~1100 palavras.

---

## Problema 3: Overfitting (Loss = 0.0)

### Sintomas:
- Treinamento: 100% acurácia, loss = 0.0
- Teste: Erra tudo

### Solução:
Adicionado regularização:
- Dropout (0.5 e 0.3)
- L2 regularization (0.01)
- Class weights

---

## Problema 4: Val accuracy = 0%

### Sintomas:
- Val accuracy permanece 0% em todos os epochs

### Causa:
Dataset com labels incorretos ou vocabulário muito pequeno.

### Solução:
Dataset V2 com labels corretos e vocabulário expandido. Val accuracy agora = 100%.

---

## Problema 5: Conversão TFLite falha com GRU/LSTM

### Sintomas:
```
'tf.TensorListReserve' op requires element_shape to be static
```

### Causa:
GRU/LSTM usam operações dinâmicas não suportadas pelo TFLite.

### Solução:
Usar modelo `simple`:
```bash
python main.py run --model-type simple
```

---

## Como Debugar

### 1. Verificar vocabulário:
```bash
python -c "import pickle; wi = pickle.load(open('data/processed/word_index.pkl', 'rb')); print(f'Vocabulário: {len(wi)} palavras')"
```

### 2. Verificar dataset:
```bash
python -c "
import json
data = json.load(open('data/balanced_behavior_dataset.json'))
print(f'Total: {len(data)}')
from collections import Counter
labels = [item['metadata']['label'] for item in data]
print(Counter(labels))
"
```

### 3. Verificar configuração:
```bash
python -c "from src.config import MAX_WORDS; print(f'MAX_WORDS = {MAX_WORDS}')"
```

---

## Métricas Esperadas

### Treinamento:
- **Train Acurácia:** 95-99%
- **Val Acurácia:** 95-100%
- **Train Loss:** 0.01-0.10
- **Val Loss:** 0.01-0.05

### Teste:
- **Acurácia:** 80-90%
- **"Good morning"** → SAFE
- **"I don't know where I am"** → WARNING/CRITICAL
- **"Who are you? Get out!"** → CRITICAL

---

## Red Flags (Problemas)

| Sintoma | Problema | Solução |
|---------|----------|---------|
| Loss = 0.0 | Overfitting | Aumentar Dropout |
| Train = 100% | Memorização | Mais regularização |
| Vocab < 500 | Dataset pequeno | Usar dataset V2 |
| Val << Train | Overfitting | L2, Early stopping |

---

# 7. Referências

## Documentação Oficial
- **TensorFlow Lite:** https://www.tensorflow.org/lite
- **TensorFlow Lite Micro:** https://www.tensorflow.org/lite/microcontrollers
- **Keras:** https://keras.io/

## ESP32
- **TFLite Micro ESP32:** https://github.com/espressif/esp-tflite-micro
- **Edge Impulse:** https://www.edgeimpulse.com/
- **ESP32 I2S Audio:** https://github.com/atomic14/esp32-i2s-mic-test

## Tutoriais
- **Edge Impulse ESP32:** https://docs.edgeimpulse.com/docs/tutorials/esp32
- **Overfitting:** https://www.tensorflow.org/tutorials/keras/overfit_and_underfit
- **Class Weights:** https://www.tensorflow.org/tutorials/structured_data/imbalanced_data

---

## Dicas Finais

1. **Comece simples:** Use `python main.py run` para executar tudo automaticamente
2. **Use Edge Impulse:** É mais fácil que TFLite Micro para ESP32
3. **Modelo Simple:** Use `--model-type simple` para ESP32 (menor tamanho)
4. **Verifique logs:** Todos os logs são salvos em `logs/pipeline_run_*.txt`
5. **Dataset V2:** O dataset expandido resolve problemas de vocabulário e labels

---

**Modelo pronto para ESP32!**
- Arquivo: `outputs/behavior_model_quantized.tflite`
- Tamanho: ~633 KB
- Formato: INT8 quantizado
