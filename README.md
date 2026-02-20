# Projeto Jair — Monitoramento de Pacientes com Demência

Classificador de comportamentos perigosos em pacientes com demência usando TensorFlow Lite no ESP32. O dispositivo analisa frases em tempo real e classifica em três níveis de risco.

---

## Índice

1. [Visão Geral](#1-visão-geral)
2. [Arquitetura do Modelo](#2-arquitetura-do-modelo)
3. [Pipeline Python — Treinar e Exportar](#3-pipeline-python--treinar-e-exportar)
4. [ESP32 — Compilar e Usar](#4-esp32--compilar-e-usar)
5. [Troubleshooting](#5-troubleshooting)
6. [Integração com Microfone I2S](#6-integração-com-microfone-i2s)

---

## 1. Visão Geral

### Classes

| Classe | Código | Exemplos |
|--------|--------|---------|
| **SAFE** | 0 | "Good morning", "I feel great", "Let's have lunch" |
| **WARNING** | 1 | "I have a fever", "I forgot my keys", "I feel dizzy" |
| **CRITICAL** | 2 | "I don't know where I am", "Get out of my house", "Help I am lost" |

### Estrutura do Projeto

```
Projeto-Jair/
├── retrain_full.py            # Pipeline de treino atual
├── augment_dataset.py         # Geração de dataset aumentado
├── main.py                    # CLI do pipeline original (main.py run/train/test)
├── src/                       # Código-fonte Python
│   ├── config/settings.py
│   ├── data_processor.py
│   └── models/behavior_classifier.py
├── data/
│   ├── balanced_behavior_dataset.json   # Dataset original (100K exemplos)
│   └── augmented_dataset.json           # Dataset aumentado (109K exemplos)
├── outputs/
│   ├── behavior_model_esp32.h5          # Modelo Keras atual
│   └── behavior_model_dense_only.tflite # Modelo TFLite atual
├── behavior_classifier/       # Sketch Arduino para ESP32
│   ├── behavior_classifier.ino
│   ├── model_data.h           # Gerado por retrain_full.py
│   ├── embedding_weights.h    # Gerado por retrain_full.py
│   ├── vocabulary.h           # Gerado por retrain_full.py
│   ├── constants.h/cpp
│   └── output_handler.h/cpp
└── archive/                   # Scripts antigos de experimento
```

---

## 2. Arquitetura do Modelo

O modelo é dividido em duas partes para contornar operações não suportadas pelo TFLite Micro (`CAST`, `SELECT`, `ADD`, etc. que o Embedding layer adiciona automaticamente):

```
PYTHON (treino):
  Texto → Tokenização → Índices → Embedding(925×32) → GlobalAvgPool → Dense(16,relu) → Dense(3,softmax)

ESP32 (inferência):
  Texto → Tokenização → Lookup em embedding_weights.h → Média (32 floats)
                                                              ↓
                                               TFLite: Dense(16,relu) → Dense(3,softmax)
                                                              ↓
                                                   SAFE / WARNING / CRITICAL
```

### Por que GlobalAveragePooling?

A média dos vetores de embedding é **independente de posição** — "fever" contribui igual onde quer que apareça na frase. Isso simplifica a inferência no ESP32: basta acumular os embeddings e dividir pelo número de palavras.

### Componentes gerados

| Arquivo | Tamanho | Descrição |
|---------|---------|-----------|
| `model_data.h` | 3.9 KB | Apenas Dense layers (FULLY_CONNECTED + RELU + SOFTMAX) |
| `embedding_weights.h` | 337 KB | Matriz 925×32 floats para lookup |
| `vocabulary.h` | 19 KB | 925 palavras → índices |

### Dataset

| Classe | Exemplos | Peso no treino |
|--------|----------|----------------|
| SAFE | 63.000 | 1.0× |
| WARNING | 13.000 | 4.85× |
| CRITICAL | 33.000 | 1.91× |

Os pesos compensam o desbalanceamento para o modelo aprender WARNING adequadamente.

---

## 3. Pipeline Python — Treinar e Exportar

### Configuração do ambiente

```bash
# Criar venv (primeira vez)
py -3.10 -m venv .venv

# Ativar (Windows)
.\.venv\Scripts\activate.bat

# Instalar dependências
pip install -r requirements.txt
```

### Gerar dataset aumentado (opcional)

Adiciona 9.000 exemplos com vocabulário de saúde (fever, sick, dizzy, headache, etc.):

```bash
python augment_dataset.py
```

### Treinar e exportar

```bash
python retrain_full.py
```

Isso faz tudo automaticamente:
1. Carrega `data/augmented_dataset.json`
2. Constrói vocabulário e processa sequências
3. Treina `Embedding → GlobalAvgPool → Dense(16) → Dense(3)` com class weights
4. Exporta os três arquivos `.h` para `behavior_classifier/`
5. Roda 14 frases de teste e exibe acurácia

**Resultado esperado:** 14/14 (100%) nas frases de teste.

### Pipeline alternativo (main.py)

O `main.py` oferece um pipeline completo com mais opções de modelo:

```bash
# Pipeline completo
python main.py run --model-type simple

# Etapas individuais
python main.py prepare
python main.py train --model-type lstm
python main.py convert
python main.py test
python main.py infer "I don't know where I am"
```

| Tipo | Arquitetura | Tamanho TFLite | Uso |
|------|-------------|----------------|-----|
| `simple` | Embedding → GlobalMaxPool → Dense | ~633 KB (INT8) | ESP32 |
| `gru` | Embedding → GRU(48) → Dense | ~1 MB | servidor |
| `lstm` | Embedding → LSTM(64) → Dense | ~1.5 MB | servidor |

---

## 4. ESP32 — Compilar e Usar

### Pré-requisitos

- Arduino IDE 1.8+ ou PlatformIO
- Biblioteca `TensorFlowLite_ESP32` (Library Manager)
- ESP32 ou ESP32-S3

> Se o exemplo `hello_world` do TFLite já compilou no seu ambiente, este projeto também compila — usa a mesma estrutura.

### Passos

**1. Treinar e gerar os arquivos `.h`:**
```bash
python retrain_full.py
```

**2. Abrir no Arduino IDE:**
```
File → Open → behavior_classifier/behavior_classifier.ino
```

**3. Configurar placa:**
```
Tools → Board → ESP32 Dev Module
Tools → Port → [sua porta COM]
Tools → Partition Scheme → Default 4MB with spiffs
```

**4. Compilar e fazer upload:**

Clique em **Upload** (→). Primeira compilação demora ~3-5 min por causa do `embedding_weights.h`.

**5. Testar no Serial Monitor (115200 baud):**

```
Digite: I have a fever
→ [!] WARNING

Digite: I don't know where I am
→ [!!!] CRITICAL

Digite: Good morning
→ [OK] SAFE
```

### Frases de teste

**SAFE:** "Good morning" / "I feel good today" / "Let's have lunch" / "Thank you"

**WARNING:** "I have a fever" / "I am feeling sick" / "I have a headache" / "I feel dizzy" / "I forgot my keys" / "I am sad and lonely"

**CRITICAL:** "I don't know where I am" / "Who are you get out" / "Help I am lost" / "I cannot breathe"

### Como funciona o código C++

```cpp
// 1. Para cada palavra da frase:
int vocab_idx = word_to_index(token);           // busca linear no vocabulary.h
accum[d] += embedding_weights[vocab_idx][d];    // acumula embedding (337KB)

// 2. Calcula a média (GlobalAveragePooling)
avg_emb[d] = accum[d] / (float)word_count;     // 32 floats

// 3. Passa ao TFLite (apenas Dense layers)
text_to_avg_embedding(text, input->data.f);
interpreter->Invoke();                          // < 10ms
```

---

## 5. Troubleshooting

### "AllocateTensors() failed"

Arena insuficiente. Em `behavior_classifier.ino`:
```cpp
constexpr int kTensorArenaSize = 32 * 1024;  // aumentar se necessário
```
O modelo atual usa bem menos de 16 KB.

### "Model schema version mismatch"

Modelo gerado com versão diferente do TFLite. Re-gere:
```bash
python retrain_full.py
```

### "Didn't find op for builtin opcode 'SELECT'" (ou CAST / LESS / ADD)

Você está com um `model_data.h` antigo — gerado antes da separação Embedding/TFLite. Re-gere com `retrain_full.py`. O modelo atual usa apenas `FULLY_CONNECTED`, `RELU` e `SOFTMAX`.

### "multiple definition of `vocabulary`"

O `vocabulary.h` usa `inline` (C++17). Solução: atualize o Arduino IDE para 2.x.

### Modelo sempre retorna a mesma classe

1. Confirme que `model_data.h`, `embedding_weights.h` e `vocabulary.h` foram atualizados após o último `retrain_full.py`
2. Limpe o build: **Sketch → Clean Build**
3. Recompile

### Serial Monitor em branco

- Baud rate: **115200**
- Pressione botão **EN** no ESP32 após upload
- Use cabo USB com suporte a dados

### Upload falha ("Timed out waiting for packet header")

Segure o botão **BOOT** durante o upload, solte quando aparecer "Connecting...".

### Compilação muito lenta

Normal — `embedding_weights.h` tem 337 KB. Primeira compilação: ~3-5 min. Incrementais: ~30 seg.

### Acurácia baixa em novas frases

O vocabulário tem 925 palavras. Palavras ausentes são tratadas como padding. Para adicionar novo vocabulário:
1. Edite `augment_dataset.py` e adicione exemplos com as novas palavras
2. Execute `python augment_dataset.py && python retrain_full.py`

---

## 6. Integração com Microfone I2S

Para captura de voz em tempo real:

### Hardware (INMP441 → ESP32)

| INMP441 | ESP32 |
|---------|-------|
| VDD | 3.3V |
| GND | GND |
| SD | GPIO 32 |
| WS | GPIO 25 |
| SCK | GPIO 33 |
| L/R | GND |

### Pipeline completo

```
Microfone I2S → ESP32 → Google Speech-to-Text (WiFi) → classify() → Alerta MQTT / LED
```

### Bibliotecas adicionais (platformio.ini)

```ini
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
    bblanchon/ArduinoJson@^6.21.0
    knolleary/PubSubClient@^2.8
```

### Detecção de voz (VAD simples)

```cpp
bool detectVoice(int16_t* buffer, int size) {
    int32_t sum = 0;
    for (int i = 0; i < size; i++) sum += abs(buffer[i]);
    return (sum / size) > 500;
}
```

### Alerta via WiFi quando CRITICAL

No final de `classify()` em `behavior_classifier.ino`:
```cpp
if (probabilities[2] > 0.7) {
    HTTPClient http;
    http.begin("http://seu-servidor/alert");
    http.addHeader("Content-Type", "application/json");
    http.POST("{\"level\":\"critical\",\"text\":\"" + String(text) + "\"}");
    http.end();
}
```

### LED de status

Em `output_handler.cpp`:
```cpp
if (predicted_class == 2) digitalWrite(LED_CRITICAL, HIGH);
else if (predicted_class == 1) digitalWrite(LED_WARNING, HIGH);
else digitalWrite(LED_SAFE, HIGH);
```

---

## Referências

- [TensorFlow Lite Micro](https://www.tensorflow.org/lite/microcontrollers)
- [esp-tflite-micro (Espressif)](https://github.com/espressif/esp-tflite-micro)
- [INMP441 Datasheet](https://www.invensense.com/products/digital/inmp441/)
- [Google Cloud Speech-to-Text](https://cloud.google.com/speech-to-text/docs)
