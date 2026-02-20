// PASSO 1: Inclua o seu modelo customizado (gerado pela eloquent_tinyml)
//          Inclua este arquivo ANTES de <eloquent_tinyml.h>!
#include "behavior_model.h"

// PASSO 2: Inclua o runtime especifico da sua placa (ex: tflm_esp32)
#include <tflm_esp32.h>

// PASSO 3: Agora inclua a biblioteca eloquent_tinyml
#include <eloquent_tinyml.h>

// Includes adicionais
#include <string.h>
#include "vocabulary.h"

// Tamanho da Arena. Um valor seguro para comecar.
#define ARENA_SIZE 64 * 1024

// Cria a nossa rede neural sequencial, usando os valores do behavior_model.h
Eloquent::TF::Sequential<TF_NUM_OPS, ARENA_SIZE> classifier;


// ============================================================================
// FUNCOES AUXILIARES (sem alteracoes)
// ============================================================================

int word_to_index(const char* word) {
    for (int i = 0; i < VOCAB_SIZE; i++) {
        if (strcasecmp(word, vocabulary[i]) == 0) {
            return i;
        }
    }
    return 0; // Padding (ou <UNK>)
}

void text_to_sequence(const char* text, float* sequence) {
    for (int i = 0; i < TF_NUM_INPUTS; i++) sequence[i] = 0.0f;
    char buffer[256];
    strncpy(buffer, text, sizeof(buffer) - 1);
    buffer[sizeof(buffer) - 1] = '\0';
    int idx = 0;
    char* token = strtok(buffer, " ,.!?\n\r");
    while (token != NULL && idx < TF_NUM_INPUTS) {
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
    Serial.println("\n\n=== ESP32 Behavior Classifier com EloquentTinyML (Corrigido) ===\n");

    // Configura inputs/outputs (opcional, pois ja vem do behavior_model.h)
    classifier.setNumInputs(TF_NUM_INPUTS);
    classifier.setNumOutputs(TF_NUM_OUTPUTS);

    // Registra os operadores da rede (esta funcao eh definida em behavior_model.h)
    registerNetworkOps(classifier);

    // Inicia a rede com o nosso modelo (o array 'behaviorModel' vem de behavior_model.h)
    while (!classifier.begin(behaviorModel).isOk()) {
        Serial.print("Falha ao iniciar o classificador: ");
        Serial.println(classifier.exception.toString());
        delay(1000);
    }

    Serial.println("Modelo carregado com sucesso!");
    Serial.println("Digite uma frase no Serial Monitor...");
}

// ============================================================================
// CLASSIFICACAO
// ============================================================================
void classify(const char* text) {
    Serial.printf("\nFrase: \"%s\"\n", text);

    float sequence[TF_NUM_INPUTS];
    text_to_sequence(text, sequence);

    // A EloquentTinyML agora lida com a predicao de forma mais robusta
    if (!classifier.predict(sequence).isOk()) {
        Serial.print("Erro na inferencia: ");
        Serial.println(classifier.exception.toString());
        return;
    }

    // Acessa as probabilidades de cada classe
    float safe_prob = classifier.proba[0];
    float warning_prob = classifier.proba[1];
    float critical_prob = classifier.proba[2];

    Serial.printf("Safe: %.1f%% | Warning: %.1f%% | Critical: %.1f%%\n",
                  safe_prob * 100, warning_prob * 100, critical_prob * 100);

    // Acessa a classe com maior probabilidade (0, 1 ou 2)
    uint8_t predicted_class = classifier.classification;

    if (predicted_class == 2) Serial.println(">> [!!!] CRITICAL");
    else if (predicted_class == 1) Serial.println(">> [!] WARNING");
    else Serial.println(">> [OK] SAFE");
}

// ============================================================================
// LOOP
// ============================================================================
void loop() {
    if (Serial.available()) {
        String line = Serial.readStringUntil('\n');
        line.trim();
        if (line.length() > 0) classify(line.c_str());
    }
}
