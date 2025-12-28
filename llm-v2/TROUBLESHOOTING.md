# 🔧 Troubleshooting - LLM-v2

Problemas encontrados e soluções durante o desenvolvimento.

---

## ❌ Problema 1: Modelo classifica tudo errado

### Sintomas:
- "Good morning" → CRITICAL ❌
- "I don't know where I am" → SAFE ❌
- Acurácia < 50%

### Causa:
1. **Dataset original** tinha apenas exemplos "dangerous"
2. `data_processor.py` criava labels "safe" artificialmente quando NÃO encontrava keywords
3. Modelo aprendia padrões errados

### Solução:
✅ Criar dataset balanceado com labels corretos:
```bash
python create_balanced_dataset.py
```

---

## ❌ Problema 2: Vocabulário muito pequeno (199 palavras)

### Sintomas:
- Palavras importantes faltando: `medicine`, `pills`, `lost`, `am`
- Modelo erra frases com essas palavras
- "I don't know where I **am**!" → WARNING (esperado CRITICAL)

### Causa:
1. Dataset tinha apenas **221 palavras únicas** (frases muito repetitivas)
2. `MAX_WORDS=10000` no `.env` mas dataset não tinha 10k palavras

### Solução:
✅ Dataset balanceado agora usa **exemplos do dataset original** (40.000 exemplos variados)
```python
# create_balanced_dataset.py usa exemplos reais:
for item in dangerous_data[critical_count:]:  # 35.000 exemplos
    balanced_data.append({"label": "safe", ...})
```

---

## ❌ Problema 3: Overfitting (Loss = 0.0, Acurácia = 100%)

### Sintomas:
- Treinamento: 100% acurácia, loss = 0.0
- Teste: Erra tudo
- Modelo "memoriza" ao invés de aprender

### Causa:
1. Modelo muito simples + dataset muito pequeno
2. Sem regularização suficiente

### Solução:
✅ Adicionado:
- Dropout (0.5)
- Regularização L2 (0.01)
- Class weights para balancear classes
- Mais camadas Dense

```python
# behavior_classifier.py
layers.Dense(32, activation='relu', kernel_regularizer=l2(0.01)),
layers.Dropout(0.5),
layers.Dense(16, activation='relu', kernel_regularizer=l2(0.01)),
layers.Dropout(0.3),
```

---

## ❌ Problema 4: data_processor.py ignorava labels do dataset

### Sintomas:
- Dataset balanceado tinha `"label": "safe"` no JSON
- Mas processador re-classificava tudo com keywords
- Labels corretos eram ignorados

### Causa:
```python
# ANTES (errado):
label = self.classify_text(utterance)  # Sempre re-classifica
```

### Solução:
✅ Usar label do dataset quando disponível:
```python
# DEPOIS (correto):
dataset_label = metadata.get("label", None)
if dataset_label:
    label = {"safe": 0, "warning": 1, "critical": 2}[dataset_label]
else:
    label = self.classify_text(utterance)  # Fallback
```

---

## ❌ Problema 5: Conversão TFLite quebrava o modelo?

### Investigação:
Criamos `test_keras_direct.py` para testar Keras sem TFLite

### Resultado:
❌ **Problema NÃO era a conversão TFLite**
✅ **Problema era o modelo Keras original** (vocabulário pequeno + dataset ruim)

---

## 📊 Estado Atual (Após Correções)

### Dataset:
- ✅ **50.000 exemplos** balanceados
- ✅ **35.000 SAFE** (70%) - exemplos reais do dataset original
- ✅ **5.000 WARNING** (10%) - confusão leve
- ✅ **10.000 CRITICAL** (20%) - comportamentos perigosos
- ✅ **Labels corretos** no JSON (`metadata.label`)

### Processamento:
- ✅ Usa labels do dataset (não re-classifica)
- ✅ Vocabulário grande (todas as palavras do dataset original)
- ✅ `MAX_WORDS=10000` no `.env`

### Modelo:
- ✅ Regularização L2 (0.01)
- ✅ Dropout (0.5 e 0.3)
- ✅ Class weights para balancear
- ✅ 2 camadas Dense (32 + 16)

### TFLite:
- ✅ FLOAT32: ~2.5MB
- ✅ INT8 quantizado: ~630KB
- ✅ Pronto para ESP32

---

## 🎯 Workflow Correto

```bash
# 1. Criar dataset balanceado (apenas 1 vez)
python create_balanced_dataset.py

# 2. Preparar dados (usa labels corretos do dataset)
python main.py prepare

# 3. Treinar modelo (CPU, com regularização)
python main.py train --model-type simple

# 4. Converter para TFLite + quantizar
python main.py convert

# 5. Testar
python main.py test

# 6. Testar Keras direto (sem TFLite)
python test_keras_direct.py
```

---

## 🔍 Como Debugar

### 1. Verificar vocabulário:
```python
python test_keras_direct.py
# Mostra quais palavras estão FALTANDO no vocabulário
```

### 2. Verificar dataset:
```bash
python -c "
import json
data = json.load(open('data/balanced_behavior_dataset.json'))
print(f'Total: {len(data)}')
print(f'Labels: {set(item[\"metadata\"][\"label\"] for item in data)}')
"
```

### 3. Verificar .env:
```bash
python -c "from src.config import MAX_WORDS; print(f'MAX_WORDS = {MAX_WORDS}')"
```

### 4. Contar palavras únicas:
```bash
python -c "
import json
data = json.load(open('data/balanced_behavior_dataset.json'))
words = set()
for item in data:
    words.update(item['text'].lower().split())
print(f'Palavras únicas: {len(words)}')
"
```

---

## 📈 Métricas Esperadas

### Treinamento:
- **Acurácia:** 90-96% (não 100%!)
- **Loss:** 0.15-0.40 (não 0.0!)
- **Val Acurácia:** 85-95%
- **Val Loss:** 0.20-0.50

### Teste:
- **Acurácia:** 80-90%
- **"Good morning"** → SAFE ✓
- **"I don't know where I am"** → CRITICAL ✓
- **"I forgot my keys"** → WARNING ✓

---

## 🚨 Red Flags (Problemas)

### ⚠️ Loss = 0.0
- **Problema:** Overfitting severo
- **Solução:** Aumentar Dropout, reduzir epochs

### ⚠️ Acurácia treino = 100%
- **Problema:** Modelo está memorizando
- **Solução:** Mais regularização, mais dados

### ⚠️ Vocabulário < 500 palavras
- **Problema:** Dataset muito pequeno/repetitivo
- **Solução:** Criar dataset balanceado com mais variedade

### ⚠️ Acurácia teste << Acurácia treino
- **Problema:** Overfitting
- **Solução:** Dropout, L2, Early stopping

---

## 💡 Melhorias Futuras

1. **Data Augmentation:**
   - Adicionar sinônimos
   - Parafrasear frases
   - Back-translation

2. **Aumentar dataset:**
   - Coletar exemplos reais de pacientes
   - Usar LLM para gerar variações

3. **Modelo maior:**
   - LSTM (melhor que simple)
   - GRU (meio-termo)

4. **Ensemble:**
   - Combinar múltiplos modelos
   - Voting classifier

5. **Embeddings pré-treinados:**
   - GloVe
   - Word2Vec
   - FastText

---

## 📚 Referências

- **Overfitting:** https://www.tensorflow.org/tutorials/keras/overfit_and_underfit
- **Class Weights:** https://www.tensorflow.org/tutorials/structured_data/imbalanced_data
- **TFLite Quantization:** https://www.tensorflow.org/lite/performance/post_training_quantization
- **Regularization:** https://keras.io/api/layers/regularizers/
