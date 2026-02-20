# 🔌 Exemplo de Integração Completa

Este documento mostra como integrar o classificador de comportamentos com microfone I2S e Google Speech-to-Text para criar um sistema completo de monitoramento.

## 🎯 Arquitetura do Sistema

```
┌─────────────┐
│  Microfone  │ (I2S)
│  INMP441    │
└──────┬──────┘
       │
       │ Áudio PCM
       v
┌─────────────┐
│    ESP32    │
│  Captura    │
│   Buffer    │
└──────┬──────┘
       │
       │ WiFi (HTTPS)
       v
┌─────────────────┐
│ Google Cloud    │
│ Speech-to-Text  │
│      API        │
└────────┬────────┘
         │
         │ Texto reconhecido
         v
┌─────────────────┐
│  TFLite Model   │
│  Classificação  │
│ SAFE/WARN/CRIT  │
└────────┬────────┘
         │
         │ Resultado
         v
┌─────────────────┐
│   Ações:        │
│ - LED           │
│ - Alerta MQTT   │
│ - Log SD        │
└─────────────────┘
```

## 📋 Hardware Necessário

### Componentes
- **ESP32-S3** (recomendado) ou ESP32
- **Microfone I2S**: INMP441 ou SPH0645LM4H
- **LED RGB**: WS2812B ou similar (opcional)
- **SD Card Module** (opcional, para logs)
- **Resistores**: Pull-up para I2C se usar OLED

### Conexões INMP441 → ESP32

| INMP441 | ESP32 Pin | Função |
|---------|-----------|--------|
| VDD     | 3.3V      | Alimentação |
| GND     | GND       | Terra |
| SD      | GPIO 32   | Dados I2S |
| WS      | GPIO 25   | Word Select (L/R) |
| SCK     | GPIO 33   | Clock I2S |
| L/R     | GND       | Canal (Left) |

## 🔧 Bibliotecas Necessárias

```cpp
// platformio.ini
[env:esp32s3]
platform = espressif32
board = esp32-s3-devkitc-1
framework = arduino
monitor_speed = 115200

lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
    bblanchon/ArduinoJson@^6.21.0
    knolleary/PubSubClient@^2.8
```

## 💻 Código de Integração Completa

### 1. Cabeçalho Principal (behavior_classifier_full.ino)

```cpp
/* Behavior Classifier - Versão Completa
 * Com captura de áudio I2S + Google Speech-to-Text + Classificação
 */

#include <WiFi.h>
#include <HTTPClient.h>
#include <ArduinoJson.h>
#include <driver/i2s.h>
#include <PubSubClient.h>

// TensorFlow Lite
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_log.h"

// Nossos arquivos
#include "model_data.h"
#include "vocabulary.h"
#include "constants.h"
#include "output_handler.h"

// ============================================================================
// CONFIGURAÇÃO
// ============================================================================

// WiFi
const char* WIFI_SSID = "SUA_REDE";
const char* WIFI_PASSWORD = "SUA_SENHA";

// Google Cloud Speech-to-Text
const char* GOOGLE_API_KEY = "SUA_API_KEY";  // Obter em: console.cloud.google.com
const char* SPEECH_API_URL = "https://speech.googleapis.com/v1/speech:recognize";

// MQTT (Alertas)
const char* MQTT_SERVER = "broker.hivemq.com";
const int MQTT_PORT = 1883;
const char* MQTT_TOPIC = "dementia/alerts";

// I2S Configuração
#define I2S_WS 25      // Word Select
#define I2S_SD 32      // Serial Data
#define I2S_SCK 33     // Serial Clock
#define I2S_PORT I2S_NUM_0

// LED Status
#define LED_PIN 2
#define LED_SAFE    LOW           // Verde: Apagado
#define LED_WARNING 500           // Amarelo: Pisca devagar
#define LED_CRITICAL 100          // Vermelho: Pisca rápido

// ============================================================================
// GLOBALS
// ============================================================================

// TFLite
namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;
constexpr int kTensorArenaSize = 64 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
}

// MQTT
WiFiClient espClient;
PubSubClient mqttClient(espClient);

// Buffer de áudio
const int SAMPLE_RATE = 16000;
const int BUFFER_SIZE = 16000;  // 1 segundo
int16_t audioBuffer[BUFFER_SIZE];

// ============================================================================
// FUNÇÕES DE ÁUDIO I2S
// ============================================================================

void setupI2S() {
  i2s_config_t i2s_config = {
    .mode = (i2s_mode_t)(I2S_MODE_MASTER | I2S_MODE_RX),
    .sample_rate = SAMPLE_RATE,
    .bits_per_sample = I2S_BITS_PER_SAMPLE_16BIT,
    .channel_format = I2S_CHANNEL_FMT_ONLY_LEFT,
    .communication_format = I2S_COMM_FORMAT_I2S,
    .intr_alloc_flags = ESP_INTR_FLAG_LEVEL1,
    .dma_buf_count = 4,
    .dma_buf_len = 1024,
    .use_apll = false,
    .tx_desc_auto_clear = false,
    .fixed_mclk = 0
  };

  i2s_pin_config_t pin_config = {
    .bck_io_num = I2S_SCK,
    .ws_io_num = I2S_WS,
    .data_out_num = I2S_PIN_NO_CHANGE,
    .data_in_num = I2S_SD
  };

  i2s_driver_install(I2S_PORT, &i2s_config, 0, NULL);
  i2s_set_pin(I2S_PORT, &pin_config);
  i2s_zero_dma_buffer(I2S_PORT);

  MicroPrintf("I2S Microphone initialized");
}

void captureAudio() {
  size_t bytesRead = 0;
  i2s_read(I2S_PORT, audioBuffer, BUFFER_SIZE * sizeof(int16_t), &bytesRead, portMAX_DELAY);
  MicroPrintf("Captured %d bytes of audio", bytesRead);
}

// ============================================================================
// GOOGLE SPEECH-TO-TEXT
// ============================================================================

String audioToBase64() {
  // Converter audioBuffer para Base64
  // Implementação simplificada - usar biblioteca Base64 real
  String encoded = "";
  // ... codificação Base64 do buffer ...
  return encoded;
}

String recognizeSpeech() {
  MicroPrintf("Sending audio to Google Speech-to-Text...");

  HTTPClient http;
  http.begin(String(SPEECH_API_URL) + "?key=" + GOOGLE_API_KEY);
  http.addHeader("Content-Type", "application/json");

  // Criar JSON request
  StaticJsonDocument<2048> doc;
  doc["config"]["encoding"] = "LINEAR16";
  doc["config"]["sampleRateHertz"] = SAMPLE_RATE;
  doc["config"]["languageCode"] = "pt-BR";  // Ou "en-US"
  doc["audio"]["content"] = audioToBase64();

  String requestBody;
  serializeJson(doc, requestBody);

  // Enviar requisição
  int httpCode = http.POST(requestBody);

  String recognizedText = "";
  if (httpCode == HTTP_CODE_OK) {
    String response = http.getString();

    // Parse JSON response
    StaticJsonDocument<1024> responseDoc;
    deserializeJson(responseDoc, response);

    if (responseDoc.containsKey("results")) {
      recognizedText = responseDoc["results"][0]["alternatives"][0]["transcript"].as<String>();
      MicroPrintf("Recognized: %s", recognizedText.c_str());
    }
  } else {
    MicroPrintf("HTTP Error: %d", httpCode);
  }

  http.end();
  return recognizedText;
}

// ============================================================================
// CLASSIFICAÇÃO (Mesmo código do behavior_classifier.ino)
// ============================================================================

int word_to_index(const char* word) {
  for (int i = 0; i < kVocabSize; i++) {
    if (strcasecmp(word, vocabulary[i]) == 0) {
      return i;
    }
  }
  return 0;
}

void text_to_sequence(const char* text, float* sequence) {
  for (int i = 0; i < kSequenceLength; i++) {
    sequence[i] = 0.0f;
  }

  char buffer[256];
  strncpy(buffer, text, sizeof(buffer) - 1);
  buffer[sizeof(buffer) - 1] = '\0';

  int idx = 0;
  char* token = strtok(buffer, " ,.!?\n\r\t");
  while (token != NULL && idx < kSequenceLength) {
    sequence[idx] = (float)word_to_index(token);
    idx++;
    token = strtok(NULL, " ,.!?\n\r\t");
  }
}

int classify(const char* text, float* probabilities) {
  MicroPrintf("Classifying: \"%s\"", text);

  float sequence[kSequenceLength];
  text_to_sequence(text, sequence);

  // Preencher input tensor
  if (input->type == kTfLiteInt8) {
    for (int i = 0; i < kSequenceLength; i++) {
      input->data.int8[i] = (int8_t)sequence[i];
    }
  } else {
    for (int i = 0; i < kSequenceLength; i++) {
      input->data.f[i] = sequence[i];
    }
  }

  // Inferência
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    MicroPrintf("Invoke failed!");
    return -1;
  }

  // Extrair probabilities
  if (output->type == kTfLiteInt8) {
    float scale = output->params.scale;
    int32_t zero_point = output->params.zero_point;
    for (int i = 0; i < kNumClasses; i++) {
      probabilities[i] = (output->data.int8[i] - zero_point) * scale;
    }
  } else {
    for (int i = 0; i < kNumClasses; i++) {
      probabilities[i] = output->data.f[i];
    }
  }

  // Encontrar classe predita
  int predicted_class = 0;
  float max_prob = probabilities[0];
  for (int i = 1; i < kNumClasses; i++) {
    if (probabilities[i] > max_prob) {
      max_prob = probabilities[i];
      predicted_class = i;
    }
  }

  return predicted_class;
}

// ============================================================================
// AÇÕES BASEADAS NA CLASSIFICAÇÃO
// ============================================================================

void handleClassification(int predicted_class, const char* text, const float* probabilities) {
  // Exibir resultado
  HandleOutput(probabilities);

  // LED Status
  if (predicted_class == 2) {
    // CRITICAL: LED pisca rápido
    for (int i = 0; i < 10; i++) {
      digitalWrite(LED_PIN, HIGH);
      delay(LED_CRITICAL);
      digitalWrite(LED_PIN, LOW);
      delay(LED_CRITICAL);
    }
  } else if (predicted_class == 1) {
    // WARNING: LED pisca devagar
    digitalWrite(LED_PIN, HIGH);
    delay(LED_WARNING);
    digitalWrite(LED_PIN, LOW);
  } else {
    // SAFE: LED apagado
    digitalWrite(LED_PIN, LOW);
  }

  // Enviar alerta MQTT se CRITICAL ou WARNING
  if (predicted_class >= 1) {
    sendMQTTAlert(predicted_class, text, probabilities);
  }
}

void sendMQTTAlert(int level, const char* text, const float* probabilities) {
  if (!mqttClient.connected()) {
    mqttClient.connect("ESP32_BehaviorMonitor");
  }

  // Criar JSON com alerta
  StaticJsonDocument<512> doc;
  doc["level"] = kClassNames[level];
  doc["text"] = text;
  doc["timestamp"] = millis();
  doc["probabilities"]["safe"] = probabilities[0];
  doc["probabilities"]["warning"] = probabilities[1];
  doc["probabilities"]["critical"] = probabilities[2];

  String message;
  serializeJson(doc, message);

  mqttClient.publish(MQTT_TOPIC, message.c_str());
  MicroPrintf("Alert sent via MQTT");
}

// ============================================================================
// SETUP
// ============================================================================

void setup() {
  Serial.begin(115200);
  delay(2000);

  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  MicroPrintf("\n=== Behavior Classifier - Full System ===\n");

  // 1. Conectar WiFi
  MicroPrintf("Connecting to WiFi...");
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  while (WiFi.status() != WL_CONNECTED) {
    delay(500);
    MicroPrintf(".");
  }
  MicroPrintf("\nWiFi connected! IP: %s", WiFi.localIP().toString().c_str());

  // 2. Setup MQTT
  mqttClient.setServer(MQTT_SERVER, MQTT_PORT);

  // 3. Setup I2S Microphone
  setupI2S();

  // 4. Setup TensorFlow Lite Model
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Model schema mismatch!");
    return;
  }

  static tflite::MicroMutableOpResolver<6> resolver;
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddRelu();
  resolver.AddReduceMax();
  resolver.AddGather();
  resolver.AddReshape();

  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize
  );
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed!");
    return;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  MicroPrintf("System ready!");
  MicroPrintf("Listening for audio...\n");
}

// ============================================================================
// LOOP - PIPELINE COMPLETO
// ============================================================================

void loop() {
  // 1. Capturar áudio (1 segundo)
  captureAudio();

  // 2. Enviar para Google Speech-to-Text
  String recognizedText = recognizeSpeech();

  if (recognizedText.length() > 0) {
    // 3. Classificar comportamento
    float probabilities[kNumClasses];
    int predicted_class = classify(recognizedText.c_str(), probabilities);

    if (predicted_class >= 0) {
      // 4. Executar ações baseadas na classificação
      handleClassification(predicted_class, recognizedText.c_str(), probabilities);
    }
  }

  // Aguardar antes do próximo ciclo
  delay(2000);
}
```

## 🔐 Obter Google Cloud API Key

1. Acessar: https://console.cloud.google.com/
2. Criar novo projeto ou selecionar existente
3. Habilitar "Cloud Speech-to-Text API"
4. Credentials → Create Credentials → API Key
5. Copiar a chave e colar em `GOOGLE_API_KEY`

**⚠️ IMPORTANTE:** Não commite a API key! Use `.env` ou `secrets.h`

## 📊 Custo da API Google

- **Grátis**: 60 minutos/mês
- **Pago**: $0.006 por 15 segundos
- **Exemplo**: 1 hora/dia = ~$7/mês

## 🎯 Melhorias Possíveis

### 1. VAD (Voice Activity Detection)
```cpp
bool detectVoice(int16_t* buffer, int size) {
    int32_t sum = 0;
    for (int i = 0; i < size; i++) {
        sum += abs(buffer[i]);
    }
    int32_t avg = sum / size;
    return avg > 500;  // Threshold para voz
}
```

### 2. Cache de Resultados
```cpp
// Evitar classificar a mesma frase múltiplas vezes
String lastText = "";
int lastClass = -1;

if (recognizedText != lastText) {
    lastClass = classify(recognizedText.c_str(), probabilities);
    lastText = recognizedText;
}
```

### 3. Log em SD Card
```cpp
#include <SD.h>

void logToSD(const char* text, int level) {
    File file = SD.open("/alerts.txt", FILE_APPEND);
    if (file) {
        file.printf("%lu,%s,%d\n", millis(), text, level);
        file.close();
    }
}
```

### 4. Display OLED
```cpp
#include <Wire.h>
#include <Adafruit_SSD1306.h>

Adafruit_SSD1306 display(128, 64, &Wire, -1);

void updateDisplay(const char* text, int level) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setCursor(0, 0);
    display.println("Behavior Monitor");
    display.println();
    display.println(kClassNames[level]);
    display.println(text);
    display.display();
}
```

## 🧪 Testes

### Teste sem WiFi (Modo Debug)
```cpp
void loop() {
    if (Serial.available()) {
        String line = Serial.readStringUntil('\n');
        line.trim();
        if (line.length() > 0) {
            float probabilities[kNumClasses];
            int predicted_class = classify(line.c_str(), probabilities);
            handleClassification(predicted_class, line.c_str(), probabilities);
        }
    }
}
```

### Teste de Áudio (Sem Speech-to-Text)
```cpp
void loop() {
    captureAudio();

    // Ver nível de áudio
    int32_t sum = 0;
    for (int i = 0; i < BUFFER_SIZE; i++) {
        sum += abs(audioBuffer[i]);
    }
    MicroPrintf("Audio level: %d", sum / BUFFER_SIZE);

    delay(1000);
}
```

## 📚 Referências

- [Google Cloud Speech-to-Text](https://cloud.google.com/speech-to-text/docs)
- [ESP32 I2S Guide](https://docs.espressif.com/projects/esp-idf/en/latest/esp32/api-reference/peripherals/i2s.html)
- [INMP441 Datasheet](https://www.invensense.com/products/digital/inmp441/)
- [MQTT PubSubClient](https://pubsubclient.knolleary.net/)

---

**💡 Este é um exemplo de referência. Adapte conforme suas necessidades!**
