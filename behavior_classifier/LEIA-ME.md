# 📖 LEIA-ME - Behavior Classifier para ESP32

## 🎯 O que é isso?

Este código permite que o ESP32 classifique frases de pacientes com demência em 3 categorias:
- **SAFE** (Seguro): Comportamento normal
- **WARNING** (Atenção): Comportamento que requer atenção
- **CRITICAL** (Crítico): Situação perigosa que requer ação imediata

## 🚀 Como começar?

**Se você quer apenas testar rapidamente:**
👉 Leia: [QUICKSTART.md](QUICKSTART.md)

**Se você quer entender tudo em detalhes:**
👉 Leia: [README.md](README.md)

**Se você tentou compilar antes e não funcionou:**
👉 Leia: [DIFFERENCES.md](DIFFERENCES.md) para entender o que mudou

**Se você quer integrar com microfone e WiFi:**
👉 Leia: [INTEGRATION_EXAMPLE.md](INTEGRATION_EXAMPLE.md)

## 📁 Arquivos do Projeto

### Arquivos Principais (Você vai editar)
```
behavior_classifier.ino    ← Código principal (setup + loop)
constants.h/cpp            ← Configurações do projeto
output_handler.h/cpp       ← Como mostrar resultados
```

### Arquivos Gerados (NÃO edite!)
```
model_data.h               ← Modelo de IA (gerado por Python)
vocabulary.h               ← Dicionário de palavras (gerado por Python)
```

### Documentação
```
LEIA-ME.md                 ← Este arquivo
QUICKSTART.md              ← Começar em 5 minutos
README.md                  ← Documentação completa
DIFFERENCES.md             ← O que mudou vs versão antiga
INTEGRATION_EXAMPLE.md     ← Exemplo com microfone e WiFi
```

## 🔧 Pré-requisitos

**Hardware:**
- ESP32 ou ESP32-S3
- Cabo USB

**Software:**
- **Mesmo ambiente que compilou `hello_world`** ← Isso é tudo!
  - Arduino IDE, ou
  - PlatformIO, ou
  - ESP-IDF

**⚠️ IMPORTANTE:** Se o `hello_world` já compilou, você **não precisa instalar nada mais!**

**Python (para treinar o modelo):**
- Python 3.10
- TensorFlow

## ⚡ Início Rápido (5 minutos)

### 1. Treinar e exportar modelo
```bash
cd llm-v2
python main.py run --model-type simple
```

### 2. Abrir no Arduino IDE
```
Abra: behavior_classifier.ino
```

### 3. Compilar e fazer upload
```
Tools → Board → ESP32 Dev Module
Tools → Upload
```

### 4. Testar no Serial Monitor
```
Digite: I don't know where I am
Resultado: [!!!] CRITICAL
```

## 🎓 O que este código faz?

```
Você digita uma frase
        ↓
ESP32 processa as palavras
        ↓
Modelo de IA classifica
        ↓
Mostra: SAFE/WARNING/CRITICAL
```

## 📊 Exemplos de Uso

### Entrada: "Good morning"
```
Results:
  SAFE: 98.5%
  WARNING: 1.3%
  CRITICAL: 0.2%
[OK] Predicted: SAFE (98.5%)
```

### Entrada: "I forgot my keys"
```
Results:
  SAFE: 5.2%
  WARNING: 92.1%
  CRITICAL: 2.7%
[!] Predicted: WARNING (92.1%)
```

### Entrada: "I don't know where I am"
```
Results:
  SAFE: 0.1%
  WARNING: 2.3%
  CRITICAL: 97.6%
[!!!] Predicted: CRITICAL (97.6%)
```

## 🐛 Problemas Comuns

### "Não compila!"
1. Instale biblioteca TensorFlowLite_ESP32
2. Selecione placa ESP32 Dev Module
3. Verifique se model_data.h e vocabulary.h existem

### "Modelo sempre retorna mesma classe!"
1. Re-treine o modelo: `python main.py run`
2. Teste no Python primeiro: `python main.py test`
3. Verifique se vocabulary.h tem palavras reais

### "AllocateTensors() failed"
Aumente arena em behavior_classifier.ino:
```cpp
constexpr int kTensorArenaSize = 128 * 1024;  // 128KB
```

## 📚 Próximos Passos

Depois que funcionar, você pode:

1. **Adicionar microfone I2S** para capturar voz
2. **Integrar Google Speech-to-Text** para reconhecer fala
3. **Enviar alertas via MQTT** quando detectar CRITICAL
4. **Adicionar LED** para indicação visual (Verde/Amarelo/Vermelho)
5. **Salvar histórico** em SD card

Tudo isso está explicado em: [INTEGRATION_EXAMPLE.md](INTEGRATION_EXAMPLE.md)

## 🤝 Diferenças da Versão Anterior

Se você tentou usar `esp32_tflite_micro.ino` e não funcionou, veja [DIFFERENCES.md](DIFFERENCES.md) para entender:

- Por que removemos `MicroErrorReporter`
- Por que separamos em múltiplos arquivos
- Como simplificamos o código
- Por que agora compila sem erros

## 📖 Estrutura de Aprendizado

**Nível 1 - Iniciante:** "Quero só fazer funcionar"
→ [QUICKSTART.md](QUICKSTART.md)

**Nível 2 - Intermediário:** "Quero entender como funciona"
→ [README.md](README.md)

**Nível 3 - Avançado:** "Quero integrar com microfone e WiFi"
→ [INTEGRATION_EXAMPLE.md](INTEGRATION_EXAMPLE.md)

**Nível 4 - Expert:** "Quero modificar o modelo de IA"
→ `llm-v2/README.md` (Python)

## 🎯 Checklist de Sucesso

- [ ] Código compila sem erros
- [ ] Upload para ESP32 funciona
- [ ] Serial Monitor mostra mensagens
- [ ] Frase "Good morning" → SAFE
- [ ] Frase "I don't know where I am" → CRITICAL
- [ ] Tempo de resposta < 100ms

## 💡 Dicas

✅ **Use modelo "simple"** - É o mais leve para ESP32
✅ **Teste no Python primeiro** - `python main.py test`
✅ **Leia os logs** - Serial Monitor mostra tudo
✅ **Comece simples** - Teste via Serial antes de adicionar microfone
✅ **Documente mudanças** - Se alterar o código, anote o que fez

❌ **Não edite model_data.h** - É gerado automaticamente
❌ **Não use modelo LSTM** - Use "simple" para ESP32
❌ **Não ignore erros** - Leia as mensagens de erro

## 📞 Suporte

Se tiver problemas:

1. **Leia QUICKSTART.md** - Cobre 90% dos casos
2. **Leia README.md** - Documentação completa
3. **Veja DIFFERENCES.md** - Compare com código antigo
4. **Teste no Python** - `python main.py test`

## 🎉 Resultado Final

Você terá:
- ✅ ESP32 classificando frases em tempo real
- ✅ Modelo otimizado (~633KB)
- ✅ Código organizado e documentado
- ✅ Pronto para integração com microfone

---

**🚀 Bom desenvolvimento!**

Criado com base no exemplo "Hello World" oficial do TensorFlow Lite Micro.
Adaptado para classificação de comportamentos perigosos em pacientes com demência.
