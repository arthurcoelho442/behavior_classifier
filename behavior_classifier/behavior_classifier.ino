/* Behavior Classifier for ESP32
 *
 * Arquitetura:
 *   ESP32: tokeniza texto → lookup no embedding_weights.h → MÉDIA dos vetores
 *   TFLite: recebe 32 floats (média) → Dense(16) → Dense(3) → Softmax
 *
 * Sem SELECT, SELECT_V2, CAST, LESS, ADD no modelo TFLite!
 * Apenas: FULLY_CONNECTED + FULLY_CONNECTED + SOFTMAX
 *
 * Uso:
 *   1. Upload para ESP32
 *   2. Abra Serial Monitor (115200 baud)
 *   3. Digite uma frase e pressione Enter
 *   4. Modelo classifica o nível de risco
 */

#include <string.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_log.h"

#include "model_data.h"
#include "vocabulary.h"
#include "embedding_weights.h"
#include "constants.h"
#include "output_handler.h"

// Dimensão da entrada do TFLite: média dos vetores de embedding = 32 floats
#define EMBED_DIM kEmbeddingDim

// Globals
namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Tensor arena - modelo Dense only é menor, 16KB suficiente
constexpr int kTensorArenaSize = 16 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

// ============================================================================
// TEXT PROCESSING FUNCTIONS
// ============================================================================

// Converte palavra para índice no vocabulário
int word_to_index(const char* word) {
  for (int i = 0; i < VOCAB_SIZE; i++) {
    if (strcasecmp(word, vocabulary[i]) == 0) {
      return i;
    }
  }
  return 0;  // 0 = padding para palavras desconhecidas
}

// Converte texto em vetor médio de embedding (32 floats - GlobalAveragePooling)
// ESP32 faz lookup + média manualmente, sem usar TFLite para isso
void text_to_avg_embedding(const char* text, float* avg_emb) {
  // Inicializar acumulador com zeros
  float accum[kEmbeddingDim] = {0.0f};
  int word_count = 0;

  // Copiar texto para buffer (strtok modifica a string)
  char buffer[256];
  strncpy(buffer, text, sizeof(buffer) - 1);
  buffer[sizeof(buffer) - 1] = '\0';

  // Tokenizar, fazer lookup e acumular embeddings
  char* token = strtok(buffer, " ,.!?\n\r\t");
  while (token != NULL && word_count < kSequenceLength) {
    int vocab_idx = word_to_index(token);

    // Acumular vetor de embedding
    for (int d = 0; d < kEmbeddingDim; d++) {
      accum[d] += embedding_weights[vocab_idx][d];
    }

    word_count++;
    token = strtok(NULL, " ,.!?\n\r\t");
  }

  // Calcular média (GlobalAveragePooling)
  if (word_count > 0) {
    for (int d = 0; d < kEmbeddingDim; d++) {
      avg_emb[d] = accum[d] / (float)word_count;
    }
  } else {
    for (int d = 0; d < kEmbeddingDim; d++) {
      avg_emb[d] = 0.0f;
    }
  }
}

// ============================================================================
// SETUP
// ============================================================================

void setup() {
  Serial.begin(115200);
  delay(2000);

  MicroPrintf("\n=== ESP32 Behavior Classifier ===\n");
  MicroPrintf("Modelo: Dense-only (sem Embedding no TFLite)\n");
  MicroPrintf("Classes: SAFE, WARNING, CRITICAL\n\n");

  // Carregar modelo
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Versao do schema incompativel: %d != %d",
      model->version(), TFLITE_SCHEMA_VERSION);
    return;
  }

  // Apenas 3 operações necessárias!
  static tflite::MicroMutableOpResolver<3> resolver;
  if (resolver.AddFullyConnected() != kTfLiteOk) return;
  if (resolver.AddSoftmax() != kTfLiteOk) return;
  if (resolver.AddRelu() != kTfLiteOk) return;

  // Criar interpreter
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize
  );
  interpreter = &static_interpreter;

  // Alocar tensores
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    MicroPrintf("AllocateTensors() falhou");
    return;
  }

  // Obter ponteiros para input/output
  input = interpreter->input(0);
  output = interpreter->output(0);

  MicroPrintf("Modelo carregado!\n");
  MicroPrintf("Input: %d floats (media de %d palavras x %d dims)\n",
    EMBED_DIM, kSequenceLength, kEmbeddingDim);
  MicroPrintf("Output: %d classes\n\n", output->dims->data[1]);
  MicroPrintf("Pronto! Digite uma frase:\n");
}

// ============================================================================
// CLASSIFICATION FUNCTION
// ============================================================================

void classify(const char* text) {
  MicroPrintf("\n--- Processando ---");
  MicroPrintf("Entrada: \"%s\"", text);

  // Converter texto em vetor médio de embedding (GlobalAveragePooling)
  // (ESP32 faz o lookup e a média, não o TFLite)
  text_to_avg_embedding(text, input->data.f);

  // Executar inferência
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    MicroPrintf("Invoke() falhou!");
    return;
  }

  // Extrair probabilidades (FLOAT32)
  float probabilities[kNumClasses];
  for (int i = 0; i < kNumClasses; i++) {
    probabilities[i] = output->data.f[i];
  }

  // Exibir resultados
  HandleOutput(probabilities);
  MicroPrintf("");
}

// ============================================================================
// LOOP - LER DA SERIAL
// ============================================================================

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() > 0) {
      classify(line.c_str());
    }
  }
  delay(10);
}
