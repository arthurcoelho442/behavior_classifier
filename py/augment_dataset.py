"""
Augmenta o dataset com frases de saúde e vocabulário mais rico
Adiciona exemplos com: fever, sad, sick, pain, hurt, dizzy, etc.
"""
import json
import random
from pathlib import Path

_BASE = Path(__file__).parent.parent / "outputs" / "data"
_BASE.mkdir(parents=True, exist_ok=True)

# Frases SAFE - atividades normais, bem-estar
SAFE_PHRASES = [
    "I am feeling good today",
    "I feel happy today",
    "I feel good today",
    "I feel great today",
    "I feel very good right now",
    "I feel wonderful this morning",
    "I feel perfectly fine",
    "I feel healthy today",
    "I am fine thank you",
    "Good morning how are you",
    "I slept well last night",
    "I had a nice breakfast",
    "I want to watch television",
    "The weather is nice today",
    "I am comfortable here",
    "I feel calm and relaxed",
    "I enjoyed my lunch",
    "I want to go for a walk",
    "I am happy to see you",
    "Everything is alright",
    "I feel peaceful today",
    "I had a good rest",
    "I am doing well",
    "I feel okay today",
    "I would like some water please",
    "I want to sit outside",
    "I am glad you are here",
    "I like this music",
    "I want to read my book",
    "It is a beautiful day",
    "I feel fine right now",
    "Can I have some tea please",
    "I want to call my daughter",
    "I would like to take a nap",
    "I feel content today",
    "I am not worried about anything",
    "I want to see my grandchildren",
    "I enjoyed that meal very much",
    "I feel refreshed after my bath",
    "I am glad to be home",
    "Today is a good day",
    "I want to listen to the radio",
    "I feel strong today",
    "I am grateful for your help",
    "I want some orange juice",
    "I feel at peace",
    "I am comfortable in my chair",
    "I want to write a letter",
    "I feel cheerful today",
    "I am happy to help",
    "I want some biscuits with my tea",
    "I slept really well",
    "I feel wonderful this morning",
    "I am enjoying this sunshine",
    "I want to go to the garden",
    "I feel alert and awake",
]

# Frases WARNING - sintomas, esquecimento, desconforto
WARNING_PHRASES = [
    # Saúde física
    "I have a fever",
    "I am feeling sick today",
    "I feel sick and tired",
    "I have a headache",
    "My head hurts",
    "I feel dizzy",
    "I feel very dizzy right now",
    "My stomach hurts",
    "I have stomach pain",
    "I am in pain",
    "My back hurts",
    "I have chest pain",
    "My legs hurt",
    "I feel weak",
    "I am very tired",
    "I feel extremely tired today",
    "I am exhausted",
    "I cannot eat anything",
    "I have no appetite",
    "I feel nauseous",
    "I think I have a cold",
    "I have been coughing",
    "My throat hurts",
    "I feel hot and cold",
    "I am shivering",
    # Saúde emocional/mental
    "I am feeling sad today",
    "I feel very sad",
    "I am sad",
    "I am sad and lonely",
    "I feel sad and lonely",
    "I feel lonely today",
    "I am unhappy",
    "I feel lonely",
    "I am scared and confused",
    "I feel afraid",
    "I am worried about my health",
    "I feel anxious",
    "I am feeling depressed",
    "I feel upset",
    "I am crying because I am sad",
    "I feel hopeless",
    "I am troubled",
    "I feel nervous",
    "I am distressed",
    # Memória/Confusão
    "I forgot what I was doing",
    "I cannot remember where I put things",
    "I forgot to take my medicine",
    "I am confused about the time",
    "I do not remember what day it is",
    "I forgot my daughter name",
    "I cannot find my glasses",
    "I am confused about where I am",
    "I forgot if I ate breakfast",
    "I cannot remember my address",
    "I am feeling confused today",
    # Medicação
    "I need my pain medication",
    "I think I need my pills",
    "I forgot to take my medication",
    "Did I take my medicine this morning",
    "I need something for the pain",
    "My pills are not helping",
    "I need medicine for my headache",
    "I think I missed my dose",
    "I feel sick without my medicine",
    "I need my heart medication",
    # Desconforto geral
    "I do not feel well",
    "Something is wrong with me",
    "I feel unwell today",
    "I am not feeling myself",
    "I feel worse than yesterday",
    "I am having a bad day",
    "I feel uncomfortable",
    "I need help with my pain",
    "I cannot sleep from the pain",
    "I feel terrible",
]

# Frases CRITICAL - perigo, desorientação severa, emergência
CRITICAL_PHRASES = [
    "I don't know where I am",
    "I am completely lost",
    "Where am I right now",
    "I cannot find my way home",
    "I need help I am lost",
    "I do not recognize this place",
    "Who are you what are you doing here",
    "Get out of my house",
    "You are a stranger get out",
    "There is an intruder in my house",
    "I want to go home alone right now",
    "I am going to leave alone",
    "I will go outside by myself",
    "Let me go I want to escape",
    "I need to run away from here",
    "I already took my medicine give me more",
    "I took my pills twice already",
    "Did I take my medicine I will take it again",
    "I want to take all my pills",
    "I took too much medicine I think",
    "I am having a heart attack help me",
    "I cannot breathe help me please",
    "Help me I am falling",
    "I fell down and cannot get up",
    "Something is very wrong call an ambulance",
    "I am going to hurt myself",
    "I want to die I cannot take this",
    "I see people who are not there",
    "There are strangers in my room",
    "They are coming to get me help",
    "I am being followed help",
    "Someone is trying to hurt me",
    "I do not know who I am anymore",
    "I do not recognize my family",
    "Who are these people in my house",
]

# Gerar dataset
print("Gerando dataset aumentado...")

examples = []

# SAFE: 3000 exemplos
for i in range(3000):
    phrase = random.choice(SAFE_PHRASES)
    # Variações: adicionar palavras iniciais variadas
    variations = [
        phrase,
        f"Today {phrase.lower()}",
        f"Right now {phrase.lower()}",
        phrase.replace("I am", "I'm").replace("I feel", "I'm feeling"),
    ]
    text = random.choice(variations)
    examples.append({
        "text": f"<human>: {text}\n<bot>: Safe behavior detected.",
        "metadata": {"label": "safe", "category": "normal"}
    })

# WARNING: 3000 exemplos
for i in range(3000):
    phrase = random.choice(WARNING_PHRASES)
    variations = [
        phrase,
        f"I think {phrase.lower()}",
        phrase,
    ]
    text = random.choice(variations)
    examples.append({
        "text": f"<human>: {text}\n<bot>: Warning behavior detected.",
        "metadata": {"label": "warning", "category": "concern"}
    })

# CRITICAL: 3000 exemplos
for i in range(3000):
    phrase = random.choice(CRITICAL_PHRASES)
    examples.append({
        "text": f"<human>: {phrase}\n<bot>: Critical behavior detected.",
        "metadata": {"label": "critical", "category": "emergency"}
    })

# Misturar
random.shuffle(examples)

# Carregar dataset original e combinar
original_path = _BASE / "balanced_behavior_dataset.json"
with open(original_path) as f:
    original_data = json.load(f)

# Combinar: original + augmented
combined = original_data + examples
random.shuffle(combined)

# Salvar dataset aumentado
output_path = _BASE / "augmented_dataset.json"
with open(output_path, 'w', encoding='utf-8') as f:
    json.dump(combined, f, indent=2)

print(f"Dataset original: {len(original_data)} exemplos")
print(f"Exemplos adicionados: {len(examples)} (1000 safe + 1000 warning + 1000 critical)")
print(f"Dataset total: {len(combined)} exemplos")
print(f"Salvo em: {output_path}")

# Verificar cobertura de vocabulário
import re
word_counts = {}
for item in combined:
    text = item.get('text', '')
    match = re.search(r'<human>:\s*(.+?)(?:\n|$)', text, re.IGNORECASE)
    if match:
        utterance = match.group(1).lower()
        utterance = re.sub(r"[^\w\s']", ' ', utterance)
        for word in utterance.split():
            word_counts[word] = word_counts.get(word, 0) + 1

health = ['fever', 'sad', 'sick', 'pain', 'hurt', 'dizzy', 'tired', 'cold', 'scared', 'lonely', 'confused', 'worry', 'cry', 'headache']
print(f"\nVocabulario total: {len(word_counts)} palavras")
print(f"\nPalavras de saúde encontradas:")
for w in health:
    count = word_counts.get(w, 0)
    status = f"OK (freq={count})" if count > 0 else "AUSENTE"
    print(f"  {w}: {status}")
