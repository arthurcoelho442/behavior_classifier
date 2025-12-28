# Projeto Jair - Monitoramento de Pacientes com Demência

Projeto dividido em dois módulos independentes para monitoramento de pacientes com demência usando IoT e IA.

## 📂 Estrutura do Projeto

```
Projeto-Jair/
├── llm/                      # 🤖 LLM - Detecção de Comportamentos (FOCO ATUAL)
│   ├── finetuning2.ipynb
│   ├── dangerous_behavior_dataset_large.json
│   └── README.md
│
└── sensor_monitoring/        # 📊 Monitoramento de Sensores (Em standby)
    └── anomaly_detection/
```

## 🎯 Módulos

### 🤖 LLM - Detecção de Comportamentos Perigosos **(ATIVO)**

Modelo Llama-3-8B fine-tunado para detectar comportamentos de risco em pacientes com demência.

**Características:**
- Detecção de fuga, desorientação, erros de medicação
- Fine-tuning com LoRA
- Dataset de ~10MB com comportamentos perigosos

📖 **[Ver documentação completa →](llm/README.md)**

### 📊 Monitoramento de Sensores **(EM STANDBY)**

Sistema de detecção de anomalias em dados de sensores IoT (temperatura, umidade, luz, etc).

**Status:** Pausado temporariamente para focar no LLM.

## 🚀 Começando

### Para trabalhar com o LLM:

```bash
cd llm/
# Ver instruções no README.md
```

## 📝 Vídeo de Referência

https://youtu.be/hzASj-mVlOs?si=rXiO87Dp6hREPD4v
