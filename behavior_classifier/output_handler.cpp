/* Behavior Classifier Output Handler
 * Implementation of output display
 */

#include "output_handler.h"
#include "constants.h"
#include "tensorflow/lite/micro/micro_log.h"

void HandleOutput(const float* probabilities) {
  // Display probabilities for each class
  MicroPrintf("Results:");
  for (int i = 0; i < kNumClasses; i++) {
    MicroPrintf("  %s: %.1f%%", kClassNames[i], probabilities[i] * 100.0f);
  }

  // Find predicted class (highest probability)
  int predicted_class = 0;
  float max_prob = probabilities[0];
  for (int i = 1; i < kNumClasses; i++) {
    if (probabilities[i] > max_prob) {
      max_prob = probabilities[i];
      predicted_class = i;
    }
  }

  // Display prediction with appropriate marker
  const char* marker;
  if (predicted_class == 2) {
    marker = "[!!!]";  // Critical
  } else if (predicted_class == 1) {
    marker = "[!]";    // Warning
  } else {
    marker = "[OK]";   // Safe
  }

  MicroPrintf("%s Predicted: %s (%.1f%%)",
              marker, kClassNames[predicted_class], max_prob * 100.0f);
}
