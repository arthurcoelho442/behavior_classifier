# Projeto Jair - Monitoramento de Pacientes com Demência

Projeto dividido em dois módulos independentes para monitoramento de pacientes com demência usando IoT e IA.

## 📂 Estrutura do Projeto

```
Projeto-Jair/
├── llm/                      # 🤖 LLM - Llama-3-8B (requer GPU)
│   ├── finetuning2.ipynb
│   ├── main.py
│   └── README.md
│
├── llm-v2/                   # 🎯 LLM-v2 - TensorFlow/CPU (RECOMENDADO PARA ESP32)
│   ├── main.py
│   ├── src/
│   └── README.md
│
└── sensor_monitoring/        # 📊 Monitoramento de Sensores (Em standby)
    └── anomaly_detection/
```

## 🎯 Módulos

### 🎯 LLM-v2 - TensorFlow/CPU **(RECOMENDADO PARA ESP32)**

Modelo **pequeno e otimizado** (~1-5MB) para detecção de comportamentos perigosos.

**Vantagens:**
- ✅ **Roda em CPU** - Não precisa de GPU
- ✅ **Modelo leve** - ~1-5MB (vs 8GB do Llama)
- ✅ **TensorFlow Lite** - Pronto para ESP32
- ✅ **Quantização INT8** - ~500KB-2MB
- ✅ **Rápido** - Inferência em milissegundos

📖 **[Ver documentação →](llm-v2/README.md)** | 🚀 **[Início rápido →](llm-v2/QUICKSTART.md)**

---

### 🤖 LLM - Llama-3-8B (Original)

Modelo Llama-3-8B fine-tunado com LoRA (requer GPU NVIDIA).

**Características:**
- Modelo generativo (gera texto)
- Tamanho: ~8GB
- **Requer GPU** obrigatoriamente
- Use Google Colab para treinar

📖 **[Ver documentação →](llm/README.md)**

**Nota:** Para ESP32, use o **LLM-v2** ao invés deste.

---

### 📊 Monitoramento de Sensores **(EM STANDBY)**

Sistema de detecção de anomalias em dados de sensores IoT (temperatura, umidade, luz, etc).

**Status:** Pausado temporariamente.

---

## 🚀 Começando

### ⭐ Para ESP32 (Recomendado):

```bash
cd llm-v2/
pip install -r requirements.txt

# Workflow completo
python main.py prepare   # Preparar dados
python main.py train     # Treinar (CPU only)
python main.py convert   # Gerar .tflite
python main.py test      # Testar

# Arquivo para ESP32:
# outputs/behavior_model_quantized.tflite (~500KB-2MB)
```

📖 **[Ver guia completo →](llm-v2/QUICKSTART.md)**

### Para LLM Original (GPU):

```bash
cd llm/
# Usar Google Colab com finetuning2.ipynb
```

## 📝 Vídeo de Referência

https://youtu.be/hzASj-mVlOs?si=rXiO87Dp6hREPD4v
