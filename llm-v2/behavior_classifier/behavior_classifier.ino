/* Behavior Classifier for ESP32
 *
 * Based on TensorFlow Lite Micro Hello World example
 * Classifies patient utterances into: SAFE, WARNING, or CRITICAL
 *
 * Usage:
 *   1. Upload to ESP32
 *   2. Open Serial Monitor (115200 baud)
 *   3. Type a sentence and press Enter
 *   4. Model will classify the behavior risk level
 */

#include <string.h>
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/micro/micro_log.h"

#include "model_data.h"
#include "vocabulary.h"
#include "constants.h"
#include "output_handler.h"

// Globals, used for compatibility with Arduino-style sketches.
namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

// Tensor arena size - adjust if needed (current: 64KB)
constexpr int kTensorArenaSize = 64 * 1024;
uint8_t tensor_arena[kTensorArenaSize];
}  // namespace

// ============================================================================
// TEXT PROCESSING FUNCTIONS
// ============================================================================

// Convert a word to its vocabulary index
int word_to_index(const char* word) {
  for (int i = 0; i < kVocabSize; i++) {
    if (strcasecmp(word, vocabulary[i]) == 0) {
      return i;
    }
  }
  return 0;  // Return 0 (padding) for unknown words
}

// Convert text to sequence of word indices
void text_to_sequence(const char* text, float* sequence) {
  // Initialize sequence with padding (0)
  for (int i = 0; i < kSequenceLength; i++) {
    sequence[i] = 0.0f;
  }

  // Copy text to buffer (strtok modifies the string)
  char buffer[256];
  strncpy(buffer, text, sizeof(buffer) - 1);
  buffer[sizeof(buffer) - 1] = '\0';

  // Tokenize and convert to indices
  int idx = 0;
  char* token = strtok(buffer, " ,.!?\n\r\t");
  while (token != NULL && idx < kSequenceLength) {
    sequence[idx] = (float)word_to_index(token);
    idx++;
    token = strtok(NULL, " ,.!?\n\r\t");
  }
}

// ============================================================================
// SETUP
// ============================================================================

void setup() {
  Serial.begin(115200);
  delay(2000);

  MicroPrintf("\n=== ESP32 Behavior Classifier ===\n");
  MicroPrintf("Model: Behavior Classification (TFLite Micro)\n");
  MicroPrintf("Classes: SAFE, WARNING, CRITICAL\n\n");

  // Map the model into a usable data structure
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf(
      "Model schema version %d not equal to supported version %d.",
      model->version(), TFLITE_SCHEMA_VERSION
    );
    return;
  }

  // Pull in only the operation implementations we need
  // Based on the model architecture (Embedding + Dense + Softmax)
  // Note: FLOAT32 model requires LESS operation
  static tflite::MicroMutableOpResolver<10> resolver;

  if (resolver.AddFullyConnected() != kTfLiteOk) {
    MicroPrintf("Failed to add FullyConnected op");
    return;
  }
  if (resolver.AddSoftmax() != kTfLiteOk) {
    MicroPrintf("Failed to add Softmax op");
    return;
  }
  if (resolver.AddRelu() != kTfLiteOk) {
    MicroPrintf("Failed to add Relu op");
    return;
  }
  if (resolver.AddReduceMax() != kTfLiteOk) {
    MicroPrintf("Failed to add ReduceMax op");
    return;
  }
  if (resolver.AddGather() != kTfLiteOk) {
    MicroPrintf("Failed to add Gather op");
    return;
  }
  if (resolver.AddReshape() != kTfLiteOk) {
    MicroPrintf("Failed to add Reshape op");
    return;
  }
  if (resolver.AddDequantize() != kTfLiteOk) {
    MicroPrintf("Failed to add Dequantize op");
    return;
  }
  if (resolver.AddQuantize() != kTfLiteOk) {
    MicroPrintf("Failed to add Quantize op");
    return;
  }
  if (resolver.AddCast() != kTfLiteOk) {
    MicroPrintf("Failed to add Cast op");
    return;
  }
  if (resolver.AddLess() != kTfLiteOk) {
    MicroPrintf("Failed to add Less op");
    return;
  }

  // Build an interpreter to run the model
  static tflite::MicroInterpreter static_interpreter(
    model, resolver, tensor_arena, kTensorArenaSize
  );
  interpreter = &static_interpreter;

  // Allocate memory from the tensor_arena for the model's tensors
  TfLiteStatus allocate_status = interpreter->AllocateTensors();
  if (allocate_status != kTfLiteOk) {
    MicroPrintf("AllocateTensors() failed");
    return;
  }

  // Obtain pointers to the model's input and output tensors
  input = interpreter->input(0);
  output = interpreter->output(0);

  MicroPrintf("Model loaded successfully!\n");
  MicroPrintf("Tensor arena size: %d bytes\n", kTensorArenaSize);
  MicroPrintf("Input shape: [%d]\n", input->dims->data[1]);
  MicroPrintf("Output shape: [%d]\n\n", output->dims->data[1]);
  MicroPrintf("Ready! Type a sentence and press Enter:\n");
}

// ============================================================================
// CLASSIFICATION FUNCTION
// ============================================================================

void classify(const char* text) {
  MicroPrintf("\n--- Processing ---");
  MicroPrintf("Input: \"%s\"", text);

  // Convert text to sequence
  float sequence[kSequenceLength];
  text_to_sequence(text, sequence);

  // Fill input tensor based on type
  if (input->type == kTfLiteInt8) {
    // Quantized INT8 model
    for (int i = 0; i < kSequenceLength; i++) {
      input->data.int8[i] = (int8_t)sequence[i];
    }
  } else {
    // Float32 model
    for (int i = 0; i < kSequenceLength; i++) {
      input->data.f[i] = sequence[i];
    }
  }

  // Run inference
  TfLiteStatus invoke_status = interpreter->Invoke();
  if (invoke_status != kTfLiteOk) {
    MicroPrintf("Invoke failed!");
    return;
  }

  // Extract output probabilities
  float probabilities[kNumClasses];
  if (output->type == kTfLiteInt8) {
    // Dequantize INT8 output
    float scale = output->params.scale;
    int32_t zero_point = output->params.zero_point;
    for (int i = 0; i < kNumClasses; i++) {
      probabilities[i] = (output->data.int8[i] - zero_point) * scale;
    }
  } else {
    // Float32 output
    for (int i = 0; i < kNumClasses; i++) {
      probabilities[i] = output->data.f[i];
    }
  }

  // Display results
  HandleOutput(probabilities);
  MicroPrintf("");  // Blank line
}

// ============================================================================
// LOOP - READ FROM SERIAL
// ============================================================================

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    line.trim();
    if (line.length() > 0) {
      classify(line.c_str());
    }
  }
  delay(10);  // Small delay to reduce CPU usage
}
