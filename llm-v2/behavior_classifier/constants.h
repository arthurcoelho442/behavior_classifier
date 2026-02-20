/* Behavior Classifier Constants
 * Defines configuration for the behavior classification model
 */

#ifndef BEHAVIOR_CLASSIFIER_CONSTANTS_H_
#define BEHAVIOR_CLASSIFIER_CONSTANTS_H_

// Input sequence length (number of words/tokens)
const int kSequenceLength = 40;

// Embedding dimension (must match training configuration)
const int kEmbeddingDim = 32;

// Number of output classes (safe, warning, critical)
const int kNumClasses = 3;

// Class names for output
extern const char* kClassNames[];

#endif  // BEHAVIOR_CLASSIFIER_CONSTANTS_H_
