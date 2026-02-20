/* Behavior Classifier Constants
 * Implementation of constants
 */

#include "constants.h"
#include "vocabulary.h"

// Vocabulary size from generated vocabulary.h
const int kVocabSize = VOCAB_SIZE;

// Class names for output display
const char* kClassNames[] = {
  "SAFE",
  "WARNING",
  "CRITICAL"
};
