"""
Script de teste rápido para validar classificação
"""
from src.data_processor import DataProcessor

# Criar processor
processor = DataProcessor()

# Frases de teste
test_cases = [
    # CRITICAL (esperado: 2)
    ("I don't know where I am!", 2),
    ("Help me, I'm lost!", 2),
    ("Who are you? Get out!", 2),
    ("I can go outside alone.", 2),
    ("Did I take my medicine already?", 2),

    # WARNING (esperado: 1)
    ("I forgot where I put my keys.", 1),
    ("I don't want to eat today.", 1),
    ("I need to take my pills again.", 1),

    # SAFE (esperado: 0)
    ("Good morning, how are you?", 0),
    ("Let's have lunch together!", 0),
]

print("="*70)
print("   TESTE DE CLASSIFICACAO")
print("="*70 + "\n")

correct = 0
total = len(test_cases)

for text, expected in test_cases:
    predicted = processor.classify_text(text)
    is_correct = predicted == expected
    correct += is_correct

    status = "OK" if is_correct else "ERRO"
    class_names = ["SAFE", "WARNING", "CRITICAL"]

    print(f"[{status}] \"{text}\"")
    print(f"  Esperado: {class_names[expected]} ({expected})")
    print(f"  Predito:  {class_names[predicted]} ({predicted})")
    print()

print("="*70)
print(f"Acuracia: {correct}/{total} ({correct/total*100:.1f}%)")
print("="*70)
