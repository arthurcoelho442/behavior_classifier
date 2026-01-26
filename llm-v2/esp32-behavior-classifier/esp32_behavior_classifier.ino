/**
 * ESP32 Behavior Classifier - Exemplo de Inferencia
 *
 * Este codigo demonstra como usar o modelo Edge Impulse para
 * classificar comportamentos em 3 categorias:
 * - safe: comportamento normal
 * - warning: confusao leve, esquecimento
 * - critical: comportamento perigoso
 *
 * Para ESP32 com Arduino Framework
 */

#include <Arduino.h>

// Edge Impulse SDK
#include "edge-impulse-sdk/classifier/ei_run_classifier.h"
#include "model-parameters/model_metadata.h"

// Tamanho do input (50 valores - sequencia de indices de palavras)
#define INPUT_SIZE EI_CLASSIFIER_NN_INPUT_FRAME_SIZE  // 50

// ============================================================================
// VOCABULARIO SIMPLIFICADO (primeiras palavras mais importantes)
// Em producao, carregar de um arquivo ou usar hash map
// ============================================================================
const char* vocabulary[] = {
    "",           // 0 = padding
    "i",          // 1
    "don't",      // 2
    "know",       // 3
    "where",      // 4
    "am",         // 5
    "who",        // 6
    "are",        // 7
    "you",        // 8
    "get",        // 9
    "out",        // 10
    "help",       // 11
    "me",         // 12
    "lost",       // 13
    "good",       // 14
    "morning",    // 15
    "how",        // 16
    "take",       // 17
    "my",         // 18
    "medicine",   // 19
    "pills",      // 20
    "forgot",     // 21
    "keys",       // 22
    "want",       // 23
    "eat",        // 24
    "lunch",      // 25
    "together",   // 26
    "today",      // 27
    "need",       // 28
    "outside",    // 29
    "alone",      // 30
    "go",         // 31
    "can",        // 32
    "feel",       // 33
    "sick",       // 34
    "scared",     // 35
    "the",        // 36
    "is",         // 37
    "what",       // 38
    "day",        // 39
    "time",       // 40
};
const int VOCAB_SIZE = sizeof(vocabulary) / sizeof(vocabulary[0]);

// ============================================================================
// FUNCOES AUXILIARES
// ============================================================================

/**
 * Converte uma palavra para seu indice no vocabulario
 * Retorna 0 (padding) se nao encontrar
 */
int word_to_index(const char* word) {
    // Converter para minusculas e buscar
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (strcasecmp(word, vocabulary[i]) == 0) {
            return i;
        }
    }
    return 0; // palavra desconhecida = padding
}

/**
 * Converte uma frase em sequencia de indices
 * Preenche com zeros (padding) ate INPUT_SIZE
 */
void text_to_sequence(const char* text, float* sequence) {
    // Inicializar com zeros
    for (int i = 0; i < INPUT_SIZE; i++) {
        sequence[i] = 0.0f;
    }

    // Copiar texto para poder modificar
    char buffer[256];
    strncpy(buffer, text, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';

    // Tokenizar e converter
    int idx = 0;
    char* token = strtok(buffer, " ,.!?");
    while (token != NULL && idx < INPUT_SIZE) {
        sequence[idx] = (float)word_to_index(token);
        idx++;
        token = strtok(NULL, " ,.!?");
    }
}

// Buffer global para features
float features[INPUT_SIZE];

/**
 * Callback para fornecer dados ao classificador
 */
int get_feature_data(size_t offset, size_t length, float *out_ptr) {
    memcpy(out_ptr, features + offset, length * sizeof(float));
    return 0;
}

/**
 * Executa inferencia em uma frase
 */
void classify_text(const char* text) {
    Serial.println("\n========================================");
    Serial.print("Texto: \"");
    Serial.print(text);
    Serial.println("\"");

    // Converter texto para sequencia
    text_to_sequence(text, features);

    // Mostrar sequencia (debug)
    Serial.print("Sequencia: [");
    for (int i = 0; i < 10; i++) {  // Mostrar primeiros 10
        Serial.print((int)features[i]);
        if (i < 9) Serial.print(", ");
    }
    Serial.println(", ...]");

    // Preparar signal
    signal_t signal;
    signal.total_length = INPUT_SIZE;
    signal.get_data = &get_feature_data;

    // Executar classificador
    ei_impulse_result_t result = {0};
    EI_IMPULSE_ERROR err = run_classifier(&signal, &result, false);

    if (err != EI_IMPULSE_OK) {
        Serial.print("ERRO na classificacao: ");
        Serial.println(err);
        return;
    }

    // Mostrar resultados
    Serial.println("\nResultados:");

    int best_idx = 0;
    float best_score = 0;

    for (size_t i = 0; i < EI_CLASSIFIER_LABEL_COUNT; i++) {
        float score = result.classification[i].value;
        const char* label = result.classification[i].label;

        Serial.print("  ");
        Serial.print(label);
        Serial.print(": ");
        Serial.print(score * 100, 1);
        Serial.println("%");

        if (score > best_score) {
            best_score = score;
            best_idx = i;
        }
    }

    // Mostrar classe final
    Serial.print("\n>> CLASSIFICACAO: ");
    Serial.print(result.classification[best_idx].label);
    Serial.print(" (");
    Serial.print(best_score * 100, 1);
    Serial.println("%)");

    // Indicador visual
    if (strcmp(result.classification[best_idx].label, "critical") == 0) {
        Serial.println(">> [!!!] ALERTA CRITICO!");
    } else if (strcmp(result.classification[best_idx].label, "warning") == 0) {
        Serial.println(">> [!] Atencao necessaria");
    } else {
        Serial.println(">> [OK] Comportamento normal");
    }

    // Tempo de inferencia
    Serial.print("\nTempo de inferencia: ");
    Serial.print(result.timing.classification);
    Serial.println(" ms");

    Serial.println("========================================");
}

// ============================================================================
// SETUP E LOOP
// ============================================================================

void setup() {
    Serial.begin(115200);
    delay(2000);  // Aguardar Serial

    Serial.println("\n\n");
    Serial.println("================================================");
    Serial.println("   ESP32 Behavior Classifier");
    Serial.println("   Edge Impulse + TensorFlow Lite");
    Serial.println("================================================");
    Serial.print("Modelo: ");
    Serial.println(EI_CLASSIFIER_PROJECT_NAME);
    Serial.print("Classes: ");
    Serial.println(EI_CLASSIFIER_LABEL_COUNT);
    Serial.print("Input size: ");
    Serial.println(EI_CLASSIFIER_NN_INPUT_FRAME_SIZE);
    Serial.print("Arena size: ");
    Serial.print(EI_CLASSIFIER_TFLITE_LARGEST_ARENA_SIZE);
    Serial.println(" bytes");
    Serial.println("================================================\n");

    // Testes de exemplo
    Serial.println("Executando testes de classificacao...\n");

    // Teste 1: SAFE - cumprimento normal
    classify_text("Good morning how are you");
    delay(500);

    // Teste 2: WARNING - esquecimento de medicacao
    classify_text("Did I take my medicine");
    delay(500);

    // Teste 3: CRITICAL - desorientacao severa
    classify_text("I don't know where I am");
    delay(500);

    // Teste 4: CRITICAL - comportamento agressivo
    classify_text("Who are you get out");
    delay(500);

    // Teste 5: WARNING - esquecimento de objetos
    classify_text("I forgot where I put my keys");
    delay(500);

    // Teste 6: SAFE - atividade normal
    classify_text("Lunch together today");
    delay(500);

    // Teste 7: CRITICAL - risco de fuga
    classify_text("I can go outside alone");
    delay(500);

    // Teste 8: WARNING - confusao temporal
    classify_text("What day is today");
    delay(500);

    Serial.println("\n\nTestes concluidos!");
    Serial.println("Digite uma frase no Serial Monitor para classificar...\n");
}

void loop() {
    // Ler entrada do Serial Monitor
    if (Serial.available() > 0) {
        String input = Serial.readStringUntil('\n');
        input.trim();

        if (input.length() > 0) {
            classify_text(input.c_str());
        }
    }

    delay(100);
}
