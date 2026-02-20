#include <TensorFlowLite_ESP32.h>
#include <string.h> // Adicionado para strcasecmp e strtok

/**
 * ESP32 Behavior Classifier - Versao TFLite Micro "Puro"
 * Sincronizada com os includes da biblioteca TensorFlowLite_ESP32
 */

#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

// Nossos arquivos gerados
#include "model_data.h"
#include "vocabulary.h"

// Globais
namespace {
tflite::ErrorReporter* error_reporter = nullptr;
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Aumentamos a arena para suportar o modelo de comportamento (que eh maior que o sine)
// 64KB eh um bom ponto de partida para modelos de texto pequenos
constexpr int kTensorArenaSize = 64 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

// Configuracao de tokens
const int INPUT_LENGTH = 50;

// ============================================================================
// FUNCOES AUXILIARES
// ============================================================================

int word_to_index(const char* word) {
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (strcasecmp(word, vocabulary[i]) == 0) {
            return i;
        }
    }
    return 0; // Padding
}

void text_to_sequence(const char* text, float* sequence) {
    for (int i = 0; i < INPUT_LENGTH; i++) sequence[i] = 0.0f;
    char buffer[256];
    strncpy(buffer, text, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';
    int idx = 0;
    char* token = strtok(buffer, " ,.!?\n\r");
    while (token != NULL && idx < INPUT_LENGTH) {
        sequence[idx] = (float)word_to_index(token);
        idx++;
        token = strtok(NULL, " ,.!?\n\r");
    }
}

// ============================================================================
// SETUP
// ============================================================================
void setup() {
    Serial.begin(115200);
    delay(2000);
    Serial.println("\n\n=== ESP32 TFLite Micro Behavior Classifier ===\n");

    // Logger
    static tflite::MicroErrorReporter micro_error_reporter;
    error_reporter = &micro_error_reporter;

    // Carregar Modelo
    model = tflite::GetModel(g_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) {
        TF_LITE_REPORT_ERROR(error_reporter, "Model schema version %d not supported", model->version());
        return;
    }

    // Resolver
    // Usamos MicroMutableOpResolver para adicionar apenas as ops que o modelo precisa.
    // Isso reduz o tamanho do binario e pode evitar conflitos de biblioteca,
    // como o erro de 'assignment of read-only member' em flatbuffers.
    static tflite::MicroMutableOpResolver<5> resolver;
    resolver.AddFullyConnected();
    resolver.AddSoftmax();
    resolver.AddReduceMax(); // Usado para GlobalMaxPooling1D
    resolver.AddRelu();
    resolver.AddGather();  // Usado pela camada de Embedding

    // Interpretador
    static tflite::MicroInterpreter static_interpreter(
        model, resolver, tensor_arena, kTensorArenaSize, error_reporter
    );
    interpreter = &static_interpreter;

    // Alocar Tensores
    if (interpreter->AllocateTensors() != kTfLiteOk) {
        TF_LITE_REPORT_ERROR(error_reporter, "AllocateTensors() failed");
        return;
    }

    // Ponteiros
    input = interpreter->input(0);
    output = interpreter->output(0);

    Serial.println("Modelo carregado com sucesso!");
    Serial.println("Digite uma frase no Serial Monitor...");
}

// ============================================================================
// CLASSIFICACAO
// ============================================================================
void classify(const char* text) {
    Serial.printf("\nFrase: \"%s\"\n", text);

    float sequence[INPUT_LENGTH];
    text_to_sequence(text, sequence);

    // Preencher Input
    if (input->type == kTfLiteInt8) {
        for (int i = 0; i < INPUT_LENGTH; i++) {
            input->data.int8[i] = (int8_t)sequence[i];
        }
    } else {
        for (int i = 0; i < INPUT_LENGTH; i++) {
            input->data.f[i] = sequence[i];
        }
    }

    // Inferencia
    if (interpreter->Invoke() != kTfLiteOk) {
        TF_LITE_REPORT_ERROR(error_reporter, "Invoke failed");
        return;
    }

    // Processar Output
    float prob[3];
    if (output->type == kTfLiteInt8) {
        float scale = output->params.scale;
        int32_t zero_point = output->params.zero_point;
        for(int i=0; i<3; i++) prob[i] = (output->data.int8[i] - zero_point) * scale;
    } else {
        for(int i=0; i<3; i++) prob[i] = output->data.f[i];
    }

    Serial.printf("Safe: %.1f%% | Warning: %.1f%% | Critical: %.1f%%\n", 
                  prob[0]*100, prob[1]*100, prob[2]*100);
                  
    if (prob[2] > 0.5) Serial.println(">> [!!!] CRITICAL");
    else if (prob[1] > 0.5) Serial.println(">> [!] WARNING");
    else Serial.println(">> [OK] SAFE");
}

void loop() {
    if (Serial.available()) {
        String line = Serial.readStringUntil('\n');
        line.trim();
        if (line.length() > 0) classify(line.c_str());
    }
}
