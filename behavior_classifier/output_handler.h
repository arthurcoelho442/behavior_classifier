/* Behavior Classifier Output Handler
 * Handles the output of classification results
 */

#ifndef BEHAVIOR_CLASSIFIER_OUTPUT_HANDLER_H_
#define BEHAVIOR_CLASSIFIER_OUTPUT_HANDLER_H_

#include "tensorflow/lite/c/common.h"

// Called to display classification results
// probabilities: array of 3 floats [safe, warning, critical]
void HandleOutput(const float* probabilities);

#endif  // BEHAVIOR_CLASSIFIER_OUTPUT_HANDLER_H_
