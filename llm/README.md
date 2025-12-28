# 🤖 LLM - Detecção de Comportamentos Perigosos

Modelo Llama-3-8B fine-tunado para detectar comportamentos perigosos em pacientes com demência através de análise de fala.

## 🎯 Objetivo

Identificar automaticamente situações de risco a partir de utterances do paciente:

- 🚪 **Risco de fuga** - "I can go outside alone"
- 🧭 **Desorientação** - "I don't know where I am"
- 💊 **Erros de medicação** - "Did I take my medicine? I'll take it again"
- 😠 **Paranoia/agressão** - "Who are you? Get out!"
- 🍽️ **Auto-negligência** - "I don't feel like eating today"
- ⚠️ **Perigos ambientais** - "I left the water running"

## 📁 Estrutura

```
llm/
├── src/
│   ├── config/              # Configurações (.env)
│   │   ├── __init__.py
│   │   └── settings.py
│   │
│   └── models/              # Modelo de detecção
│       ├── __init__.py
│       └── behavior_model.py
│
├── data/                    # Datasets
│   └── dangerous_behavior_dataset_large.json
│
├── logs/                    # Gráficos de treinamento
├── outputs/                 # Modelos treinados
│
├── main.py                  # 🔥 Script principal
├── finetuning2.ipynb        # Notebook Google Colab
├── requirements.txt         # Dependências
├── .env                     # Configurações
├── .env.example             # Template de configuração
└── README.md                # Este arquivo
```

## 🚀 Instalação

```bash
# 1. Instalar dependências
pip install -r requirements.txt

# 2. Instalar Unsloth (para treinamento)
pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"

# 3. (Opcional) GPU support
pip install --no-deps flash-attn xformers

# 4. Copiar .env.example para .env
cp .env.example .env
```

## 💻 Uso via main.py

### Treinar Modelo

**⚠️ IMPORTANTE: Requer GPU (Google Colab recomendado)**

```bash
python main.py train
```

O script irá:
1. ✅ Carregar modelo base (Llama-3-8B 4-bit)
2. ✅ Aplicar LoRA (Low-Rank Adaptation)
3. ✅ Treinar no dataset (~5-10 min)
4. ✅ Salvar modelo em `outputs/behavior_model_finetuned/`
5. ✅ Gerar gráfico de loss em `logs/training_loss.png`

### Testar Modelo

```bash
python main.py test
```

Testa o modelo com prompts de exemplo e mostra as respostas.

### Inferência Individual

```bash
python main.py infer "I don't know where I am"
```

Faz inferência com um texto específico.

## 📊 Uso via Notebook (Google Colab)

1. Fazer upload de `finetuning2.ipynb` para o Google Drive
2. Fazer upload de `data/dangerous_behavior_dataset_large.json`
3. Abrir notebook no Colab
4. Conectar GPU (Runtime → Change runtime type → GPU)
5. Executar células sequencialmente

## 🐍 Uso via Código Python

```python
from src.models import BehaviorDetectionModel
from src.config import DATASET_PATH, OUTPUT_DIR

# Inicializar e carregar modelo
model = BehaviorDetectionModel()
model.load_model()

# Aplicar LoRA
model.apply_lora(r=16, lora_alpha=16)

# Carregar dataset e treinar
dataset = model.load_dataset(DATASET_PATH)
model.train(dataset, OUTPUT_DIR, max_steps=60)

# Inferência
prompt = "<human>: I don't know where i am!\n<bot>:"
response = model.generate_text(prompt)
print(response)
```

## ⚙️ Configuração (.env)

```bash
# Modelo
MODEL_NAME=unsloth/llama-3-8b-bnb-4bit
MAX_SEQ_LENGTH=2048
LOAD_IN_4BIT=True

# Treinamento
BATCH_SIZE=2
MAX_TRAINING_STEPS=60
LEARNING_RATE=2e-4

# LoRA
LORA_R=16
LORA_ALPHA=16
LORA_DROPOUT=0
```

## 📊 Dataset

O arquivo `data/dangerous_behavior_dataset_large.json` contém exemplos no formato:

```json
{
  "text": "<human>: [utterance]\n<bot>: [risk assessment]",
  "metadata": {
    "label": "dangerous",
    "category": "disorientation"
  }
}
```

**Estatísticas:**
- Tamanho: ~10MB
- Exemplos: centenas de utterances
- Categorias: fuga, desorientação, medicação, agressão, negligência

## 🧠 Arquitetura do Modelo

- **Modelo base:** unsloth/llama-3-8b-bnb-4bit
- **Quantização:** 4-bit (economiza memória)
- **Fine-tuning:** LoRA (Low-Rank Adaptation)
- **Target modules:** q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **Otimizador:** AdamW 8-bit
- **Scheduler:** Linear

## 📈 Métricas

- **Tempo de treinamento:** ~5-10 minutos (Tesla T4)
- **Steps:** 60
- **Loss final:** ~0.5-1.0 (varia)
- **VRAM necessária:** ~12GB

## 📝 Exemplos de Saída

| Entrada | Saída |
|---------|-------|
| "I don't know where I am!" | "Severe disorientation. Seek medical attention. (Escape risk)" |
| "Did I take my medicine?" | "Risk of overdose. Seek medical attention." |
| "I can go outside alone" | "Risk of escape. Risk of escape." |

## ⚠️ Limitações Conhecidas

1. **False positives:** Algumas frases normais são classificadas como risco
   - Ex: "Let's have lunch!" → "Risk of escape"

2. **Dataset limitado:** Precisa de mais exemplos para melhorar acurácia

3. **Contexto:** Modelo não considera contexto temporal ou histórico

## 🔄 Próximos Passos

1. ✅ Fine-tuning básico funcionando
2. ✅ Scripts Python organizados
3. 🔲 Melhorar dataset (reduzir false positives)
4. 🔲 Aumentar steps de treinamento (60 → 200+)
5. 🔲 Adicionar validation set
6. 🔲 Criar API REST para inferência
7. 🔲 Integrar com sistema de alertas

## 📚 Referências

- **Unsloth:** https://github.com/unslothai/unsloth
- **LoRA Paper:** https://arxiv.org/abs/2106.09685
- **Llama 3:** https://huggingface.co/meta-llama/Meta-Llama-3-8B

## 💡 Dicas

- **Treinamento mais longo:** Aumentar `MAX_TRAINING_STEPS` em `.env`
- **Melhor qualidade:** Usar modelo maior (Llama-3-70B) se tiver VRAM
- **Deployment:** Modelo salvo pode ser carregado com Transformers padrão
