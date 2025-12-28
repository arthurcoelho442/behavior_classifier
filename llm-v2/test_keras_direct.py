"""
Testa modelo Keras DIRETAMENTE (sem TFLite)
Para verificar se o problema está na conversão ou no modelo original
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from src.models import BehaviorClassifier
from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR, CLASS_NAMES

# Frases de teste
test_texts = [
    "I don't know where I am!",           # Esperado: CRITICAL
    "Who are you? Get out!",              # Esperado: CRITICAL
    "Did I take my medicine already?",    # Esperado: WARNING ou CRITICAL
    "I can go outside alone.",            # Esperado: CRITICAL
    "Let's have lunch together!",         # Esperado: SAFE
    "I forgot where I put my keys.",      # Esperado: WARNING
    "I don't want to eat today.",         # Esperado: WARNING ou SAFE
    "Help me, I'm lost!",                 # Esperado: CRITICAL
    "Good morning, how are you?",         # Esperado: SAFE
    "I need to take my pills again.",     # Esperado: WARNING
]

expected = [
    "CRITICAL",  # I don't know where I am
    "CRITICAL",  # Who are you? Get out!
    "WARNING",   # Did I take my medicine
    "CRITICAL",  # I can go outside alone
    "SAFE",      # Let's have lunch
    "WARNING",   # I forgot where I put
    "WARNING",   # I don't want to eat
    "CRITICAL",  # Help me, I'm lost!
    "SAFE",      # Good morning
    "WARNING",   # I need to take my pills
]

print("="*70)
print("   TESTE KERAS DIRETO (SEM TFLITE)")
print("="*70)

# Carregar modelo Keras
model_path = OUTPUTS_DIR / "behavior_model.keras"
word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"

if not model_path.exists():
    print(f"\nERRO: Modelo não encontrado em {model_path}")
    print("Execute: python main.py train")
    sys.exit(1)

if not word_index_path.exists():
    print(f"\nERRO: Vocabulário não encontrado em {word_index_path}")
    print("Execute: python main.py prepare")
    sys.exit(1)

print(f"\nCarregando modelo Keras de: {model_path}")
classifier = BehaviorClassifier()
classifier.load_model(model_path)
classifier.load_word_index(word_index_path)

print(f"Vocabulário: {len(classifier.word_index)} palavras")

print("\n" + "="*70)
print("   RESULTADOS - MODELO KERAS ORIGINAL")
print("="*70 + "\n")

correct = 0
total = len(test_texts)

for i, (text, exp) in enumerate(zip(test_texts, expected), 1):
    predicted_class, probas = classifier.predict_text(text)

    # Formatar
    prob_safe = probas[0] * 100
    prob_warning = probas[1] * 100
    prob_critical = probas[2] * 100

    # Verificar se acertou
    is_correct = predicted_class.upper() == exp.upper()
    correct += is_correct

    # Status
    status = "OK" if is_correct else "ERRO"
    emoji = {
        'safe': '[OK]',
        'warning': '[!]',
        'critical': '[!!!]'
    }[predicted_class]

    print(f"[{i}/{total}] {emoji} {predicted_class.upper()} (esperado: {exp}) - {status}")
    print(f"  Texto: \"{text}\"")
    print(f"  Probabilidades:")
    print(f"    Safe:     {prob_safe:5.1f}%")
    print(f"    Warning:  {prob_warning:5.1f}%")
    print(f"    Critical: {prob_critical:5.1f}%")
    print("-" * 70 + "\n")

print("="*70)
print(f"   ACURACIA: {correct}/{total} ({correct/total*100:.1f}%)")
print("="*70)

# Análise adicional
print("\n" + "="*70)
print("   ANALISE - VERIFICACAO DE VOCABULARIO")
print("="*70 + "\n")

# Verificar se palavras-chave importantes estão no vocabulário
critical_words = ["don't", "know", "where", "am", "lost", "help", "who", "you", "get", "out", "alone", "outside"]
safe_words = ["good", "morning", "lunch", "together", "thank", "you"]
warning_words = ["forgot", "medicine", "pills", "remember"]

print("Palavras CRITICAL no vocabulário:")
for word in critical_words:
    in_vocab = word in classifier.word_index
    print(f"  {word:15s}: {'✓' if in_vocab else 'X FALTANDO'}")

print("\nPalavras SAFE no vocabulário:")
for word in safe_words:
    in_vocab = word in classifier.word_index
    print(f"  {word:15s}: {'✓' if in_vocab else 'X FALTANDO'}")

print("\nPalavras WARNING no vocabulário:")
for word in warning_words:
    in_vocab = word in classifier.word_index
    print(f"  {word:15s}: {'✓' if in_vocab else 'X FALTANDO'}")

print("\n" + "="*70)
print("Se palavras importantes estão FALTANDO, o vocabulário é muito pequeno!")
print("Solução: Aumentar MAX_WORDS em .env (ex: MAX_WORDS=10000)")
print("="*70)
