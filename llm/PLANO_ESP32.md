# 🎯 PLANO: LLM para ESP32

## Objetivo
Rodar modelo de detecção de comportamentos perigosos **diretamente no ESP32**, quantizado e otimizado.

## ⚠️ Desafios Principais

### Limitações do ESP32:
- **RAM**: ~520KB (ESP32-S3 tem até 512KB PSRAM)
- **Flash**: 4-16MB
- **CPU**: 240MHz dual-core
- **Sem GPU**: Processamento puramente em CPU

### Problema Atual:
- **Llama-3-8B**: ~8GB de parâmetros (mesmo em 4-bit)
- **Impossível** rodar no ESP32 diretamente

## 💡 Soluções Viáveis

### Opção 1: Modelo Minúsculo (RECOMENDADO) ✅

Usar modelos **extremamente pequenos** otimizados para microcontroladores:

**A) TinyBERT / DistilBERT**
- Tamanho: ~60-130MB (pode quantizar para ~15-30MB)
- Arquitetura: Encoder-only (classificação)
- Viável?: **Talvez**, com quantização agressiva

**B) Criar Modelo Custom Pequeno**
- Arquitetura: MLP simples ou LSTM pequeno
- Dataset: Seu dangerous_behavior_dataset_large.json
- Tamanho: 1-10MB
- Viável?: **SIM** ✅

**C) Usar Embeddings + Classificador**
- Pré-processar: Gerar embeddings das frases
- Classificador: SVM, Random Forest, ou rede neural pequena
- Tamanho: <5MB
- Viável?: **SIM** ✅

### Opção 2: Edge Computing (Híbrido)

**ESP32 como Cliente + Servidor Edge**
- ESP32: Captura áudio/texto
- Envia para: Raspberry Pi / Servidor local
- Servidor: Roda Llama-3-8B ou similar
- ESP32: Recebe resposta

### Opção 3: Keyword Detection (Mais Simples)

**Detecção de palavras-chave no ESP32**
- Técnica: Regex, Trie trees, ou embeddings pequenos
- Palavras: "don't know", "where am I", "medicine", etc.
- Score: Calcula risco baseado em keywords
- Viável?: **SIM** ✅ (mais simples e eficiente)

## 🚀 Plano Recomendado

### Fase 1: Criar Modelo Pequeno para Classificação

#### 1.1 Preparar Dataset
```python
# Converter dataset para formato de classificação
# Input: "I don't know where I am"
# Output: classe (0=safe, 1=dangerous, 2=critical)
```

#### 1.2 Treinar Modelo Pequeno
Opções:
- **TensorFlow Lite**: Rede neural pequena (1-3 camadas)
- **Scikit-learn**: Random Forest + TF-IDF
- **Custom**: LSTM pequeno com embeddings

#### 1.3 Quantização
- **INT8**: Reduz 4x o tamanho
- **Pruning**: Remove conexões desnecessárias
- **Distillation**: Transfere conhecimento do Llama para modelo pequeno

#### 1.4 Converter para ESP32
- **TensorFlow Lite Micro**: Oficialmente suportado no ESP32
- **ONNX Runtime**: Alternativa
- **Custom C++**: Implementação manual

### Fase 2: Implementação ESP32

#### 2.1 Componentes Necessários
```
ESP32 + Microphone (INMP441 ou similar)
├── Captura de áudio
├── Speech-to-Text (Edge Impulse ou Google Speech API)
├── Modelo TFLite rodando localmente
└── Alerta via WiFi/BLE
```

#### 2.2 Stack Tecnológico
- **Framework**: ESP-IDF ou Arduino
- **ML**: TensorFlow Lite Micro
- **Audio**: I2S para microfone
- **STT**: Pode precisar de serviço externo (WiFi)

### Fase 3: Otimizações

- Vocabulário reduzido (apenas palavras relevantes)
- Quantização INT8
- Execução em chunks (streaming)
- Cache de resultados comuns

## 📋 Arquitetura Proposta

### Arquitetura 1: Totalmente Local (ESP32)
```
Microfone → ESP32 [Audio Processing] → [Keyword Detection] → Alerta
```
**Vantagem**: Sem internet, baixa latência
**Desvantagem**: Menos preciso

### Arquitetura 2: Híbrida (Recomendada)
```
Microfone → ESP32 → [WiFi] → Raspberry Pi/Server [Llama-3] → ESP32 → Alerta
```
**Vantagem**: Precisão alta
**Desvantagem**: Requer WiFi

### Arquitetura 3: Cloud
```
Microfone → ESP32 → [WiFi] → Google Cloud/AWS → Llama-3 → ESP32 → Alerta
```
**Vantagem**: Escalável
**Desvantagem**: Custo, latência, privacidade

## 🛠️ Próximos Passos Práticos

### Passo 1: Provar Conceito (1-2 semanas)
```python
# 1. Simplificar dataset para classificação binária
# 2. Treinar modelo PEQUENO com TensorFlow/Keras
# 3. Converter para TFLite
# 4. Testar tamanho e precisão
```

### Passo 2: Otimizar (1 semana)
```python
# 1. Quantização INT8
# 2. Pruning
# 3. Reduzir vocabulário
# 4. Benchmark de velocidade
```

### Passo 3: Implementar ESP32 (2-3 semanas)
```cpp
// 1. Setup TensorFlow Lite Micro
// 2. Carregar modelo na flash
// 3. Capturar texto (via Serial ou STT)
// 4. Executar inferência
// 5. Enviar alerta
```

## 📊 Estimativas de Tamanho

| Abordagem | Tamanho | Precisão | Viabilidade ESP32 |
|-----------|---------|----------|-------------------|
| Llama-3-8B | 8GB | Muito Alta | ❌ Impossível |
| TinyBERT | 60MB | Alta | ⚠️ Difícil |
| DistilBERT quantizado | 15-30MB | Média-Alta | ⚠️ Possível (ESP32-S3) |
| LSTM Custom | 1-5MB | Média | ✅ Sim |
| MLP + TF-IDF | <1MB | Baixa-Média | ✅ Sim |
| Keyword Matching | <100KB | Baixa | ✅ Sim (mais fácil) |

## 🎯 Recomendação Final

**Para ESP32, sugiro:**

1. **Curto Prazo**: Keyword detection (rápido, funcional)
2. **Médio Prazo**: LSTM pequeno + TFLite (melhor precisão)
3. **Longo Prazo**: Modelo híbrido (ESP32 + Raspberry Pi)

## 📚 Ferramentas Necessárias

- **TensorFlow Lite**: Conversão de modelos
- **Edge Impulse**: Plataforma para ML em microcontroladores
- **ESP-IDF**: Framework ESP32
- **TensorFlow Lite Micro**: Runtime para ESP32

## ❓ Perguntas para Decidir

1. **Internet disponível?** Se sim, considere modelo híbrido
2. **Latência crítica?** Se sim, modelo local (menos preciso)
3. **Privacidade crítica?** Se sim, tudo local
4. **Budget?** TFLite Micro é gratuito, Cloud tem custos

## 🔗 Próximo Passo

Vamos começar por:
1. Simplificar o dataset para classificação
2. Treinar modelo pequeno (LSTM ou MLP)
3. Converter para TFLite
4. Testar no computador
5. Portar para ESP32

**Quer que eu comece criando o script de treinamento do modelo pequeno?**
