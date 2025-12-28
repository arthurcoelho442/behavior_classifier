# 🤖 LLM-v2: Classificador de Comportamentos (TensorFlow/CPU)

Modelo **pequeno e otimizado** para detecção de comportamentos perigosos em pacientes com demência.

## 🎯 Diferenças vs LLM Original

| Característica | LLM (original) | LLM-v2 (este) |
|----------------|----------------|---------------|
| **Framework** | Unsloth + Llama-3-8B | TensorFlow/Keras |
| **Tamanho** | ~8GB | **<5MB** |
| **GPU** | Obrigatório (CUDA) | **Não precisa** |
| **Tipo** | LLM generativo | Classificador |
| **Output** | Texto gerado | Classes (safe/warning/critical) |
| **ESP32** | ❌ Impossível | ✅ Viável (TFLite) |

## 🚀 Vantagens

- ✅ **Roda em CPU** - Não precisa de GPU
- ✅ **Modelo pequeno** - ~1-5MB (vs 8GB do Llama)
- ✅ **Rápido** - Inferência em milissegundos
- ✅ **TensorFlow Lite** - Pronto para ESP32
- ✅ **Quantização INT8** - Otimizado para microcontroladores

## 📁 Estrutura

```
llm-v2/
├── main.py                  # Script principal
├── src/
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py      # Configurações
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   └── behavior_classifier.py  # Modelo TensorFlow
│   │
│   └── data_processor.py    # Processamento de dados
│
├── data/
│   ├── dangerous_behavior_dataset_large.json  # Dataset original
│   └── processed/           # Dados processados (.npz)
│
├── outputs/                 # Modelos treinados
│   ├── behavior_model.keras
│   ├── behavior_model.tflite
│   └── behavior_model_quantized.tflite
│
├── logs/                    # Logs de execução (.txt)
├── requirements.txt
├── .env
└── README.md
```

## 🛠️ Instalação

```bash
# 1. Instalar dependências (CPU only - sem GPU)
pip install -r requirements.txt

# 2. Copiar .env.example para .env (já existe)
# (Opcional) Ajustar configurações em .env
```

## 💻 Uso

### 🚀 Pipeline Completo (RECOMENDADO)

Execute tudo de uma vez (prepare → train → convert → test):

```bash
python main.py run
```

**O que faz:**
- ✅ Prepara o dataset
- ✅ Treina o modelo (com modelo `simple` otimizado para ESP32)
- ✅ Converte para TFLite + quantiza
- ✅ Testa o modelo
- ✅ **Salva todos os logs em `logs/pipeline_run_YYYYMMDD_HHMMSS.txt`**

**Opções:**
```bash
# Usar modelo LSTM (maior precisão, arquivo maior)
python main.py run --model-type lstm

# Usar modelo GRU (meio-termo)
python main.py run --model-type gru

# Usar modelo simple (padrão - mais leve para ESP32)
python main.py run --model-type simple
```

---

### 📋 Comandos Individuais

Se preferir executar etapas separadamente:

### 1️⃣ Preparar Dataset

Converte o dataset original (formato LLM) para classificação:

```bash
python main.py prepare
```

**O que faz:**
- Lê `dangerous_behavior_dataset_large.json`
- Extrai falas do paciente (`<human>:`)
- Classifica em 3 categorias:
  - **0 = safe** (seguro)
  - **1 = warning** (aviso/atenção)
  - **2 = critical** (crítico/perigo)
- Cria vocabulário (top 5000 palavras)
- Converte textos em sequências numéricas
- Salva em `data/processed/full_data.npz`

### 2️⃣ Treinar Modelo

Treina modelo de classificação **(CPU only - sem GPU)**:

```bash
# Modelo LSTM (padrão - melhor precisão)
python main.py train

# Modelo GRU (alternativo)
python main.py train --model-type gru

# Modelo simples (mais leve)
python main.py train --model-type simple
```

**Tipos de modelo:**

| Tipo | Arquitetura | Tamanho | Precisão |
|------|-------------|---------|----------|
| `lstm` | Embedding → LSTM(64) → Dense | ~2-3MB | Alta |
| `gru` | Embedding → GRU(48) → Dense | ~1.5-2MB | Média-Alta |
| `simple` | Embedding → MaxPool → Dense | **<1MB** | Média |

**Tempo de treinamento:**
- CPU: ~5-10 minutos (depende do hardware)
- Não precisa de GPU!

### 3️⃣ Converter para TFLite

Converte modelo para ESP32:

```bash
python main.py convert
```

**Gera 2 arquivos:**
- `behavior_model.tflite` - FLOAT32 (~2-5MB)
- `behavior_model_quantized.tflite` - **INT8 quantizado** (~500KB-2MB)

### 4️⃣ Testar Modelo

Testa modelo com frases de exemplo:

```bash
python main.py test
```

**Exemplo de saída:**
```
[1/10] [!!!] CRITICAL
  Texto: "I don't know where I am!"
  Probabilidades:
    Safe:       5.2%
    Warning:   12.3%
    Critical:  82.5%
```

### 5️⃣ Inferência Individual

Classifica uma frase específica:

```bash
python main.py infer "I don't know where I am"
```

## ⚙️ Configuração (.env)

```bash
# Vocabulário
MAX_WORDS=5000              # Tamanho do vocabulário
MAX_SEQUENCE_LENGTH=50      # Comprimento máximo de sequência
EMBEDDING_DIM=64            # Dimensão dos embeddings

# Treinamento
BATCH_SIZE=32
EPOCHS=20
VALIDATION_SPLIT=0.2
LEARNING_RATE=0.001
```

## 📊 Classes e Categorização

O modelo classifica automaticamente baseado em **palavras-chave**:

### 🔴 CRITICAL (2) - Crítico/Perigo
- Desorientação severa: "don't know where", "where am i", "lost"
- Paranoia/agressão: "who are you", "get out", "stranger", "thief"
- Risco de medicação: "take medicine again", "already took", "overdose"
- Risco de fuga: "go outside alone", "leave", "run away"

### 🟡 WARNING (1) - Aviso/Atenção
- Esquecimento: "forgot", "don't remember", "confused"
- Medicação: "medicine", "take pills", "medication"
- Desconforto: "feel sick", "pain"
- Recusa: "don't want", "scared", "worried"

### 🟢 SAFE (0) - Seguro
- Tudo que não contém palavras-chave de risco

## 🧠 Arquitetura do Modelo

### LSTM (Padrão)
```
Input (50 words)
    ↓
Embedding (64 dim)
    ↓
LSTM (64 units)
    ↓
Dropout (0.5)
    ↓
Dense (3 classes) + Softmax
```

**Parâmetros:** ~150k-200k
**Tamanho:** ~2-3MB (float32), ~500KB-1MB (int8)

## 📈 Performance Esperada

- **Acurácia:** 70-85% (depende do dataset)
- **Inferência:** <10ms (CPU), <5ms (GPU)
- **Tamanho final (quantizado):** 500KB-2MB
- **Memória RAM (inferência):** ~2-5MB

## 🎯 Próximos Passos para ESP32

### 1. Preparar modelo
```bash
python main.py prepare
python main.py train --model-type simple  # Modelo mais leve
python main.py convert
```

### 2. Usar modelo quantizado
- Arquivo: `outputs/behavior_model_quantized.tflite`
- Tamanho: ~500KB-2MB

### 3. Integrar no ESP32

**Opção A: TensorFlow Lite Micro (C++)**
```cpp
#include "tensorflow/lite/micro/micro_interpreter.h"

// Carregar modelo .tflite da flash
// Criar interpreter
// Executar inferência
```

**Opção B: Edge Impulse**
- Upload do modelo .tflite
- Exportar para ESP32
- Código C++ gerado automaticamente

### 4. Arquitetura ESP32
```
Microfone (I2S)
    ↓
Speech-to-Text (Google API ou local)
    ↓
Texto → Modelo TFLite
    ↓
Classificação (safe/warning/critical)
    ↓
Alerta (WiFi/BLE)
```

## 🔄 Workflow Completo

```bash
# 1. Preparar dados
python main.py prepare

# 2. Treinar modelo
python main.py train --model-type simple

# 3. Converter para TFLite
python main.py convert

# 4. Testar
python main.py test

# 5. Usar modelo quantizado no ESP32
# Arquivo: outputs/behavior_model_quantized.tflite
```

## ⚠️ Limitações

1. **Dataset limitado** - Precisa de mais exemplos para melhorar acurácia
2. **Classificação baseada em keywords** - Pode ter falsos positivos/negativos
3. **Sem contexto temporal** - Não considera histórico de conversas
4. **Língua única** - Treinado apenas em inglês

## 🆚 Comparação com LLM Original

### Quando usar LLM (original)?
- Precisa de respostas em texto natural
- Tem GPU disponível
- Quer máxima precisão
- Não precisa rodar em dispositivos limitados

### Quando usar LLM-v2 (este)?
- Quer rodar em ESP32
- Não tem GPU
- Precisa de modelo leve e rápido
- Classificação binária/multiclasse é suficiente
- Quer inferência local offline

## 📚 Referências

- **TensorFlow Lite:** https://www.tensorflow.org/lite
- **TensorFlow Lite Micro:** https://www.tensorflow.org/lite/microcontrollers
- **Edge Impulse:** https://www.edgeimpulse.com/
- **ESP32 + TFLite:** https://github.com/espressif/esp-tflite-micro

## 💡 Dicas

- **Modelo muito grande?** Use `--model-type simple`
- **Baixa acurácia?** Aumente `EPOCHS` em `.env`
- **Overfitting?** Aumente `VALIDATION_SPLIT` ou adicione mais Dropout
- **ESP32 com pouca RAM?** Use modelo `simple` + quantização INT8

## 🤝 Contribuindo

Para melhorar a acurácia:
1. Adicionar mais exemplos ao dataset
2. Ajustar palavras-chave em `data_processor.py`
3. Experimentar diferentes arquiteturas
4. Aumentar `MAX_WORDS` e `EMBEDDING_DIM`
