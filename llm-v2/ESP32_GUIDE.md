# 🔌 Guia de Integração ESP32

Como usar o modelo TFLite no ESP32 para detecção de comportamentos perigosos.

## 📋 Pré-requisitos

### Hardware
- **ESP32-S3** (recomendado - tem 512KB PSRAM)
- ou **ESP32** (funciona, mas com modelo mais limitado)
- Microfone I2S (INMP441 ou similar)
- Conexão WiFi (para Speech-to-Text)

### Software
- Modelo treinado: `outputs/behavior_model_quantized.tflite`
- PlatformIO ou Arduino IDE
- TensorFlow Lite Micro ou Edge Impulse

## 🎯 Opções de Integração

### Opção 1: Edge Impulse (RECOMENDADO - Mais Fácil) ✅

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

5. **Código exemplo (gerado automaticamente):**
```cpp
#include <edge-impulse-sdk.h>

// Inicializar modelo
ei_impulse_result_t result;

// Preparar input (sequência de 50 ints)
float features[50] = { ... };  // Sua sequência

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

### Opção 2: TensorFlow Lite Micro (Manual)

**Vantagens:**
- Controle total
- Sem dependências externas
- Código otimizado

**Desvantagens:**
- Mais complexo
- Requer conhecimento de C++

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
# Instalar xxd (Linux/Mac)
xxd -i outputs/behavior_model_quantized.tflite > model.h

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
#include "tensorflow/lite/schema/schema_generated.h"
#include "model.h"  // Modelo convertido

// Configuração
constexpr int kTensorArenaSize = 10 * 1024;  // 10KB
uint8_t tensor_arena[kTensorArenaSize];

// Carregar modelo
const tflite::Model* model = tflite::GetModel(model_data);

// Resolver operações
tflite::MicroMutableOpResolver<5> resolver;
resolver.AddFullyConnected();
resolver.AddSoftmax();
resolver.AddQuantize();
resolver.AddDequantize();
resolver.AddReshape();

// Criar interpreter
tflite::MicroInterpreter interpreter(
    model, resolver, tensor_arena, kTensorArenaSize
);

// Alocar tensores
interpreter.AllocateTensors();

// Input tensor
TfLiteTensor* input = interpreter.input(0);

// Preencher input (sequência de 50 ints)
for (int i = 0; i < 50; i++) {
    input->data.int8[i] = my_sequence[i];  // Sua sequência
}

// Executar inferência
interpreter.Invoke();

// Output tensor
TfLiteTensor* output = interpreter.output(0);

// Obter classe predita
int predicted_class = 0;
float max_score = output->data.f[0];
for (int i = 1; i < 3; i++) {
    if (output->data.f[i] > max_score) {
        max_score = output->data.f[i];
        predicted_class = i;
    }
}

Serial.printf("Classe: %d, Confiança: %.2f\n", predicted_class, max_score);
```

---

## 🎤 Pipeline Completo ESP32

### Arquitetura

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

### Código Completo Simplificado

```cpp
#include <WiFi.h>
#include <HTTPClient.h>
#include <driver/i2s.h>
#include <edge-impulse-sdk.h>  // ou TFLite Micro

// Configurações WiFi
const char* ssid = "seu_wifi";
const char* password = "sua_senha";

// Vocabulário (word_index do Python)
std::map<String, int> word_index = {
    {"don't", 1}, {"know", 2}, {"where", 3}, // ... (top 5000 palavras)
};

void setup() {
    Serial.begin(115200);

    // Conectar WiFi
    WiFi.begin(ssid, password);
    while (WiFi.status() != WL_CONNECTED) {
        delay(500);
    }

    // Configurar microfone I2S
    i2s_config_t i2s_config = { /* ... */ };
    i2s_driver_install(I2S_NUM_0, &i2s_config, 0, NULL);

    Serial.println("ESP32 pronto!");
}

void loop() {
    // [1] Capturar áudio
    int16_t audio_buffer[1024];
    size_t bytes_read;
    i2s_read(I2S_NUM_0, audio_buffer, sizeof(audio_buffer), &bytes_read, portMAX_DELAY);

    // [2] Enviar para Google Speech-to-Text (via WiFi)
    String text = speechToText(audio_buffer, bytes_read);

    if (text.length() > 0) {
        Serial.println("Texto: " + text);

        // [3] Converter texto para sequência
        int sequence[50] = {0};  // Padding com zeros
        textToSequence(text, sequence);

        // [4] Executar modelo TFLite
        int predicted_class = runModel(sequence);

        // [5] Ação baseada na classificação
        if (predicted_class == 2) {  // Critical
            Serial.println("ALERTA CRITICO!");
            sendAlert("Critical behavior detected: " + text);
        } else if (predicted_class == 1) {  // Warning
            Serial.println("AVISO");
            sendAlert("Warning: " + text);
        } else {
            Serial.println("OK");
        }
    }

    delay(1000);
}

// Converter texto para sequência de índices
void textToSequence(String text, int* sequence) {
    text.toLowerCase();
    int word_count = 0;

    String word = "";
    for (int i = 0; i < text.length() && word_count < 50; i++) {
        char c = text.charAt(i);
        if (c == ' ' || i == text.length() - 1) {
            if (word.length() > 0) {
                // Buscar palavra no vocabulário
                int idx = word_index.count(word) ? word_index[word] : word_index["<UNK>"];
                sequence[word_count++] = idx;
                word = "";
            }
        } else {
            word += c;
        }
    }
}

// Executar modelo (Edge Impulse)
int runModel(int* sequence) {
    float features[50];
    for (int i = 0; i < 50; i++) {
        features[i] = (float)sequence[i];
    }

    ei_impulse_result_t result;
    run_classifier(&features[0], &result, false);

    // Retornar classe com maior probabilidade
    int max_idx = 0;
    float max_val = result.classification[0].value;
    for (int i = 1; i < 3; i++) {
        if (result.classification[i].value > max_val) {
            max_val = result.classification[i].value;
            max_idx = i;
        }
    }

    return max_idx;
}

// Enviar alerta via MQTT/HTTP
void sendAlert(String message) {
    HTTPClient http;
    http.begin("http://seu-servidor.com/alert");
    http.addHeader("Content-Type", "application/json");

    String payload = "{\"message\":\"" + message + "\"}";
    int httpCode = http.POST(payload);

    http.end();
}

// Speech-to-Text (Google Cloud API)
String speechToText(int16_t* audio, size_t length) {
    // Implementar chamada à API do Google Speech-to-Text
    // Retorna texto transcrito
    return "I don't know where I am";  // Exemplo
}
```

---

## 📊 Otimizações para ESP32

### 1. Reduzir Uso de RAM

**Problema:** ESP32 tem ~520KB RAM

**Soluções:**
- Usar modelo `simple` (menor)
- Reduzir `MAX_SEQUENCE_LENGTH=30`
- Reduzir `EMBEDDING_DIM=32`
- Re-treinar com configurações menores

```bash
# Editar llm-v2/.env
MAX_WORDS=3000
MAX_SEQUENCE_LENGTH=30
EMBEDDING_DIM=32

# Re-treinar
python main.py train --model-type simple
python main.py convert
```

### 2. Vocabulário Embarcado

Exportar vocabulário para C++:

```python
# Python (llm-v2/)
import pickle

with open('data/processed/word_index.pkl', 'rb') as f:
    word_index = pickle.load(f)

# Gerar código C++
print("std::map<String, int> word_index = {")
for word, idx in list(word_index.items())[:1000]:  # Top 1000
    print(f'    {{"{word}", {idx}}},')
print("};")
```

### 3. Speech-to-Text Local

**Alternativa ao Google API:**
- **Vosk** (leve, offline): https://alphacephei.com/vosk/
- **Edge Impulse Audio** (classificação de palavras-chave)

---

## 🧪 Teste Rápido no PC

Antes de integrar no ESP32, teste localmente:

```python
# test_tflite.py
import tensorflow as tf
import numpy as np
import pickle

# Carregar vocabulário
with open('llm-v2/data/processed/word_index.pkl', 'rb') as f:
    word_index = pickle.load(f)

# Carregar modelo TFLite
interpreter = tf.lite.Interpreter(model_path='llm-v2/outputs/behavior_model_quantized.tflite')
interpreter.allocate_tensors()

# Input/output
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Testar
text = "I don't know where I am"
words = text.lower().split()
sequence = [word_index.get(word, word_index['<UNK>']) for word in words]

# Padding
padded = np.zeros((1, 50), dtype=np.int32)
padded[0, :len(sequence)] = sequence[:50]

# Inferência
interpreter.set_tensor(input_details[0]['index'], padded)
interpreter.invoke()

# Resultado
output = interpreter.get_tensor(output_details[0]['index'])
predicted_class = np.argmax(output[0])

print(f"Texto: {text}")
print(f"Classe: {predicted_class} ({['safe', 'warning', 'critical'][predicted_class]})")
print(f"Probabilidades: {output[0]}")
```

---

## 📚 Recursos

- **Edge Impulse Docs:** https://docs.edgeimpulse.com/docs/tutorials/esp32
- **TFLite Micro:** https://github.com/espressif/esp-tflite-micro
- **ESP32 I2S Audio:** https://github.com/atomic14/esp32-i2s-mic-test
- **Vosk Speech:** https://alphacephei.com/vosk/

## 💡 Dicas

1. **Comece simples:** Teste com texto hardcoded antes de adicionar microfone
2. **Use Edge Impulse:** É mais fácil que TFLite Micro
3. **Otimize gradualmente:** Primeiro faça funcionar, depois otimize
4. **Monitore RAM:** Use `ESP.getFreeHeap()` para debug
