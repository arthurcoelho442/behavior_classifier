# 🏗️ Arquitetura LLM-v2

## 📊 Visão Geral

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

## 📁 Estrutura de Arquivos

```
llm-v2/
│
├── main.py                          # 🎯 Script principal (CLI)
│
├── src/
│   ├── __init__.py
│   │
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py              # ⚙️ Configurações (.env)
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── behavior_classifier.py   # 🧠 Modelo TensorFlow/Keras
│   │
│   └── data_processor.py            # 🔄 Processamento de dataset
│
├── data/
│   ├── dangerous_behavior_dataset_large.json  # 📚 Dataset original
│   └── processed/
│       ├── full_data.npz            # 💾 Dados processados (X, y)
│       └── word_index.pkl           # 📖 Vocabulário
│
├── outputs/
│   ├── behavior_model.keras         # 🎓 Modelo treinado
│   ├── behavior_model.tflite        # 📦 TFLite (FLOAT32)
│   └── behavior_model_quantized.tflite  # 🔥 TFLite (INT8) → ESP32
│
├── logs/
│   └── training_*.png               # 📈 Gráficos de treinamento
│
├── requirements.txt                 # 📋 Dependências
├── .env                             # 🔧 Configurações locais
├── .env.example                     # 📝 Template de configuração
│
├── README.md                        # 📖 Documentação principal
├── QUICKSTART.md                    # 🚀 Início rápido
├── ESP32_GUIDE.md                   # 🔌 Guia de integração ESP32
└── ARQUITETURA.md                   # 🏗️ Este arquivo
```

---

## 🔄 Fluxo de Dados

### 1️⃣ Preparação (prepare)

```python
# Input: data/dangerous_behavior_dataset_large.json
{
    "text": "<human>: I don't know where I am!\n<bot>: Severe disorientation...",
    "metadata": {...}
}

# ↓ DataProcessor.extract_human_utterance()
"I don't know where I am!"

# ↓ DataProcessor.classify_text()
Label: 2 (critical)

# ↓ DataProcessor.create_sequences()
Sequence: [1, 523, 89, 234, 12, 56, 0, 0, ...]  # 50 ints

# Output: data/processed/full_data.npz
X: (num_samples, 50) - sequências
y: (num_samples,) - labels
```

### 2️⃣ Treinamento (train)

```python
# Input: data/processed/full_data.npz
X: (num_samples, 50)
y: (num_samples,)

# ↓ BehaviorClassifier.build_model()
model = Sequential([
    Embedding(vocab_size, 64),
    LSTM(64),
    Dropout(0.5),
    Dense(3, activation='softmax')
])

# ↓ BehaviorClassifier.train()
history = model.fit(X, y, epochs=20, validation_split=0.2)

# Output: outputs/behavior_model.keras
Modelo treinado (~2-3MB)
```

### 3️⃣ Conversão (convert)

```python
# Input: outputs/behavior_model.keras

# ↓ BehaviorClassifier.convert_to_tflite(quantize=False)
TFLite Converter → FLOAT32

# Output: outputs/behavior_model.tflite
Tamanho: ~2-5MB

# ↓ BehaviorClassifier.convert_to_tflite(quantize=True)
TFLite Converter → INT8 quantization

# Output: outputs/behavior_model_quantized.tflite
Tamanho: ~500KB-2MB ✅ (ESP32)
```

### 4️⃣ Inferência (test / infer)

```python
# Input: "I don't know where I am"

# ↓ BehaviorClassifier.text_to_sequence()
words = ["i", "don't", "know", "where", "i", "am"]
indices = [45, 1, 2, 3, 45, 67]
padded = [45, 1, 2, 3, 45, 67, 0, 0, ...]  # 50 ints

# ↓ BehaviorClassifier.predict_proba()
probabilities = [0.05, 0.12, 0.83]  # [safe, warning, critical]

# ↓ BehaviorClassifier.predict_text()
class: "critical"
confidence: 0.83 (83%)
```

---

## 🧠 Modelo Neural Network

### Arquitetura LSTM (Padrão)

```
Input: [50] (sequência de índices de palavras)
   ↓
Embedding Layer
   - Input dim: 5001 (vocabulário)
   - Output dim: 64
   - Trainable: 320,064 params
   ↓
LSTM Layer
   - Units: 64
   - Return sequences: False
   - Trainable: 33,024 params
   ↓
Dropout Layer
   - Rate: 0.5
   ↓
Dense Layer (Output)
   - Units: 3 (safe, warning, critical)
   - Activation: Softmax
   - Trainable: 195 params
   ↓
Output: [3] (probabilidades)
```

**Total de parâmetros:** ~150k-200k
**Tamanho (float32):** ~2-3MB
**Tamanho (int8 quantizado):** ~500KB-1MB

### Arquitetura Simple (Mais Leve)

```
Input: [50]
   ↓
Embedding (64 dim)
   ↓
GlobalMaxPooling1D
   ↓
Dense(32, relu)
   ↓
Dropout(0.3)
   ↓
Dense(3, softmax)
   ↓
Output: [3]
```

**Total de parâmetros:** ~50k-80k
**Tamanho (quantizado):** ~200KB-500KB ✅

---

## 🎯 Classes de Comportamento

### Sistema de Classificação

```python
CRITICAL_KEYWORDS = [
    "don't know where", "where am i", "lost",
    "who are you", "get out", "stranger",
    "take medicine again", "overdose",
    "go outside alone", "leave", "run away"
]

WARNING_KEYWORDS = [
    "forgot", "don't remember", "confused",
    "medicine", "take pills", "medication",
    "feel sick", "pain",
    "don't want", "scared", "worried"
]
```

### Mapeamento

| Classe | Valor | Descrição | Ação |
|--------|-------|-----------|------|
| **safe** | 0 | Comportamento normal | Nenhuma |
| **warning** | 1 | Atenção necessária | Log/notificação |
| **critical** | 2 | Perigo iminente | Alerta imediato |

---

## ⚙️ Configurações

### Via .env

```bash
# Vocabulário
MAX_WORDS=5000              # Top N palavras mais frequentes
MAX_SEQUENCE_LENGTH=50      # Comprimento máximo da sequência
EMBEDDING_DIM=64            # Dimensão dos embeddings

# Treinamento
BATCH_SIZE=32               # Tamanho do batch
EPOCHS=20                   # Número de épocas
VALIDATION_SPLIT=0.2        # 20% para validação
LEARNING_RATE=0.001         # Taxa de aprendizado
```

### Otimização para ESP32

```bash
# Modelo MUITO pequeno (~200KB)
MAX_WORDS=3000
MAX_SEQUENCE_LENGTH=30
EMBEDDING_DIM=32
```

---

## 🔧 CLI - Comandos

```bash
# 1. Preparar dados
python main.py prepare
# → data/processed/full_data.npz
# → data/processed/word_index.pkl

# 2. Treinar modelo
python main.py train [--model-type lstm|gru|simple]
# → outputs/behavior_model.keras

# 3. Converter para TFLite
python main.py convert
# → outputs/behavior_model.tflite
# → outputs/behavior_model_quantized.tflite

# 4. Testar modelo
python main.py test
# → Exibe resultados de frases de teste

# 5. Inferência individual
python main.py infer "texto aqui"
# → Retorna classe e probabilidades
```

---

## 📊 Performance Esperada

### Acurácia

| Dataset | Acurácia | Precisão | Recall |
|---------|----------|----------|--------|
| Treino | 85-95% | 80-90% | 80-90% |
| Validação | 70-85% | 65-80% | 65-80% |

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
| Simple | <1MB | **200KB-500KB** ✅ |

---

## 🔄 Pipeline ESP32

```
[ESP32]
   ↓
Microfone I2S → Áudio
   ↓
Speech-to-Text (WiFi/Google API)
   ↓
Texto: "I don't know where I am"
   ↓
textToSequence() → [45, 1, 2, 3, 45, 67, ...]
   ↓
TFLite Micro / Edge Impulse
   ↓
Classificação: CRITICAL (83%)
   ↓
Enviar alerta (MQTT/HTTP/BLE)
```

---

## 🧪 Testes

### Unitários (futuro)

```bash
pytest tests/
```

### Teste de integração

```bash
python main.py prepare && \
python main.py train --model-type simple && \
python main.py convert && \
python main.py test
```

---

## 📚 Dependências

```
tensorflow>=2.15.0     # Core
numpy>=1.24.0          # Arrays
python-dotenv>=1.0.0   # Config
matplotlib>=3.7.0      # Visualização (opcional)
```

**Tamanho total:** ~500MB (TensorFlow)

---

## 🚀 Próximos Passos

1. ✅ Estrutura básica criada
2. ✅ Pipeline de treino funcionando
3. ✅ Conversão para TFLite
4. 🔲 Testar modelo treinado
5. 🔲 Integrar com ESP32
6. 🔲 Adicionar Speech-to-Text
7. 🔲 Sistema de alertas
8. 🔲 Dashboard web

---

## 📖 Referências

- **TensorFlow Lite:** https://www.tensorflow.org/lite
- **TFLite Micro:** https://github.com/espressif/esp-tflite-micro
- **Edge Impulse:** https://www.edgeimpulse.com/
- **Keras:** https://keras.io/
