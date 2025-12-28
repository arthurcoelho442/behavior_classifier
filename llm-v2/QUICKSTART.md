# 🚀 Início Rápido - LLM-v2

## ⏱️ Em 5 minutos

### 1. Instalar dependências

```bash
cd llm-v2
pip install -r requirements.txt
```

**Nota:** Não precisa de GPU! Roda em CPU.

### 2. Preparar dados

```bash
python main.py prepare
```

Saída esperada:
```
[1/3] Carregando dataset...
  Total de exemplos: XXX
[2/3] Processando e classificando textos...
[3/3] Processamento concluido!
  Safe (0): XXX
  Warning (1): XXX
  Critical (2): XXX
```

### 3. Treinar modelo

```bash
python main.py train --model-type simple
```

**Por que `simple`?**
- Mais leve (~1MB)
- Treina mais rápido
- Ideal para ESP32

Tempo: ~5-10 minutos (CPU)

### 4. Converter para TFLite

```bash
python main.py convert
```

Gera 2 arquivos:
- `outputs/behavior_model.tflite` (FLOAT32)
- `outputs/behavior_model_quantized.tflite` (**INT8 - use este no ESP32**)

### 5. Testar

```bash
python main.py test
```

Ou testar uma frase específica:

```bash
python main.py infer "I don't know where I am"
```

## 📊 Comandos Úteis

```bash
# Ver ajuda
python main.py --help

# Treinar com LSTM (mais preciso, mais pesado)
python main.py train --model-type lstm

# Treinar com GRU (meio-termo)
python main.py train --model-type gru

# Inferência individual
python main.py infer "Did I take my medicine?"
```

## 🎯 Para ESP32

Use o arquivo gerado:
```
outputs/behavior_model_quantized.tflite
```

**Tamanho:** ~500KB-2MB (depende do modelo)

**Integração:**
- TensorFlow Lite Micro (C++)
- Edge Impulse (recomendado - mais fácil)

## ⚠️ Problemas Comuns

### "No module named 'tensorflow'"
```bash
pip install tensorflow
```

### "Dataset não encontrado"
Certifique-se que `data/dangerous_behavior_dataset_large.json` existe.

### "Modelo não encontrado"
Execute os comandos na ordem:
1. `prepare`
2. `train`
3. `convert`
4. `test`

## 📈 Ajustar Performance

**Melhorar acurácia:**
- Editar `.env`: aumentar `EPOCHS=30`
- Usar `--model-type lstm`

**Diminuir tamanho:**
- Usar `--model-type simple`
- Editar `.env`: `MAX_WORDS=3000`, `EMBEDDING_DIM=32`

**Treinar mais rápido:**
- Editar `.env`: `EPOCHS=10`, `BATCH_SIZE=64`

## 🆘 Ajuda

Ver documentação completa: [README.md](README.md)
