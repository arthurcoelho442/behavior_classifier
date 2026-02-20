# 🚀 Quick Start - Behavior Classifier ESP32

Guia rápido para compilar e testar o classificador de comportamentos no ESP32.

## ⚡ Setup em 5 Minutos

### 1️⃣ Pré-requisitos

```bash
# Certifique-se de ter:
✅ ESP32 conectado via USB
✅ Mesmo ambiente que compilou hello_world
```

**⚠️ IMPORTANTE:** Se o exemplo `hello_world` já compilou no seu ambiente, você **NÃO precisa instalar nada mais!** Este projeto usa a mesma estrutura.

### 2️⃣ Instalar Biblioteca TFLite (Se necessário)

**Apenas se você ainda NÃO compilou o hello_world:**

**Arduino IDE:**
1. Sketch → Include Library → Manage Libraries
2. Buscar: "TensorFlowLite_ESP32"
3. Instalar versão mais recente

**PlatformIO:**
```ini
# platformio.ini
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
```

**ESP-IDF:**
- Já inclui TFLite Micro nativamente, não precisa instalar

### 3️⃣ Gerar Arquivos do Modelo

```bash
cd llm-v2

# Executar pipeline completo (treina e exporta)
python main.py run --model-type simple

# Aguarde... (~5-10 minutos)
# ✅ Gera: model_data.h e vocabulary.h
```

### 4️⃣ Abrir Projeto

**Arduino IDE:**
```
1. File → Open
2. Navegue até: llm-v2/behavior_classifier/
3. Abra: behavior_classifier.ino
```

**PlatformIO:**
```bash
# Criar projeto
cd llm-v2/behavior_classifier
pio init --board esp32dev

# Copiar arquivos para src/
cp *.ino *.h *.cpp src/
```

### 5️⃣ Compilar e Upload

**Arduino IDE:**
```
1. Tools → Board → ESP32 Dev Module
2. Tools → Port → [Sua porta COM]
3. Clique em "Upload" (→)
4. Aguarde compilação (~2-3 min na primeira vez)
```

**PlatformIO:**
```bash
pio run -t upload
```

### 6️⃣ Testar!

```
1. Tools → Serial Monitor (115200 baud)
2. Digite: I don't know where I am
3. Pressione Enter
4. Veja o resultado:

--- Processing ---
Input: "I don't know where I am"
Results:
  SAFE: 0.1%
  WARNING: 2.3%
  CRITICAL: 97.6%
[!!!] Predicted: CRITICAL (97.6%)
```

---

## 🎯 Frases de Teste

### SAFE (Verde)
```
Good morning
How are you today
Let's have lunch
I'm feeling good
Thank you
```

### WARNING (Amarelo)
```
I forgot my keys
Did I take my medicine
I feel a bit confused
Where did I put my glasses
I don't remember
```

### CRITICAL (Vermelho)
```
I don't know where I am
Who are you? Get out!
I'll take my medicine again
I can go outside alone
Help! I'm lost!
```

---

## 🐛 Problemas Comuns

### ❌ Erro: "Model schema version mismatch"

**Solução:**
```bash
cd llm-v2
python main.py run --model-type simple
# Re-gera o modelo com versão correta
```

### ❌ Erro: "AllocateTensors() failed"

**Solução:** Edite `behavior_classifier.ino` linha 33:
```cpp
// Era:
constexpr int kTensorArenaSize = 64 * 1024;

// Mude para:
constexpr int kTensorArenaSize = 128 * 1024;  // 128KB
```

### ❌ Erro: "Failed to add [Op] op"

**Solução:** O modelo precisa de uma operação não incluída. Adicione em `setup()`:
```cpp
// Exemplo: se faltar AddMul
if (resolver.AddMul() != kTfLiteOk) {
    return;
}
```

### ❌ Serial Monitor não mostra nada

**Verificar:**
```
1. Baud rate = 115200
2. ESP32 resetado (botão EN)
3. Porta COM correta
4. Cabo USB com suporte a dados (não apenas carga)
```

### ❌ Compilação muito lenta

**Normal!** `model_data.h` tem ~2MB. Primeira compilação demora ~3-5 min.
Compilações incrementais são rápidas (~30 seg).

### ❌ Modelo sempre retorna mesma classe

**Solução:**
```bash
# 1. Testar modelo no Python primeiro
cd llm-v2
python main.py test

# 2. Se funcionar no Python, re-exportar
python main.py export_vocab

# 3. Recompilar ESP32
```

---

## 📁 Estrutura de Arquivos

```
llm-v2/behavior_classifier/
├── behavior_classifier.ino  ← Código principal
├── model_data.h             ← Modelo (gerado por Python)
├── vocabulary.h             ← Vocabulário (gerado por Python)
├── constants.h/cpp          ← Constantes do projeto
├── output_handler.h/cpp     ← Handler de saída
└── README.md                ← Documentação completa
```

**⚠️ IMPORTANTE:**
- `model_data.h` e `vocabulary.h` são **gerados automaticamente**
- **NÃO edite** esses arquivos manualmente
- Re-gere com `python main.py run` após treinar novo modelo

---

## 🔧 Customizações Rápidas

### Mudar tamanho do vocabulário

Edite `llm-v2/.env`:
```env
MAX_WORDS=3000              # Era 5000 (menor = mais rápido)
MAX_SEQUENCE_LENGTH=30      # Era 50 (menor = menos RAM)
```

Re-treine:
```bash
python main.py run --model-type simple
```

### Adicionar LED de status

Em `output_handler.cpp`, adicione:
```cpp
#define LED_PIN 2

void HandleOutput(const float* probabilities) {
    // ... código existente ...

    // Piscar LED baseado na classe
    if (predicted_class == 2) {
        // CRITICAL: Piscar rápido vermelho
        digitalWrite(LED_PIN, HIGH);
    } else if (predicted_class == 1) {
        // WARNING: Piscar devagar amarelo
        digitalWrite(LED_PIN, HIGH);
        delay(500);
        digitalWrite(LED_PIN, LOW);
    } else {
        // SAFE: Apagar LED
        digitalWrite(LED_PIN, LOW);
    }
}
```

### Enviar alerta via WiFi

Adicione no final de `classify()`:
```cpp
if (probabilities[2] > 0.5) {  // CRITICAL
    // Enviar HTTP POST
    HTTPClient http;
    http.begin("http://seu-servidor.com/alert");
    http.POST("{\"level\":\"critical\",\"text\":\"" + String(text) + "\"}");
    http.end();
}
```

---

## 📊 Performance Esperada

| Métrica | Valor |
|---------|-------|
| **Tamanho do binário** | ~1.2-1.5 MB |
| **RAM usada** | ~100-150 KB |
| **Tempo de inferência** | 10-50 ms (ESP32) |
| **Tempo de inferência** | 5-20 ms (ESP32-S3) |
| **Acurácia** | ~80-90% |

---

## 🎓 Próximos Passos

Depois que funcionar, você pode:

1. **Integrar microfone I2S**
   - Capturar áudio do paciente
   - Enviar para Google Speech-to-Text via WiFi
   - Classificar o texto retornado

2. **Adicionar display OLED**
   - Mostrar status visual
   - Exibir última classificação

3. **Criar sistema de alertas**
   - MQTT para enviar alertas
   - Notificação push para cuidadores
   - Histórico em banco de dados

4. **Melhorar o modelo**
   - Coletar mais dados reais
   - Re-treinar com exemplos específicos
   - Aumentar epochs para melhor acurácia

---

## 📚 Documentação Completa

Para mais detalhes, veja:
- **README.md** - Documentação completa
- **DIFFERENCES.md** - Comparação com versão antiga
- **llm-v2/README.md** - Documentação do modelo Python

---

## ✅ Checklist de Deploy

Antes de considerar pronto:

- [ ] Modelo compila sem erros
- [ ] Testa 10 frases diferentes
- [ ] SAFE detecta corretamente frases normais
- [ ] CRITICAL detecta situações perigosas
- [ ] Serial Monitor mostra resultados claros
- [ ] Tempo de inferência < 100ms
- [ ] Vocabulário tem palavras relevantes

---

**🎉 Pronto! Agora você tem um classificador de comportamentos rodando no ESP32!**

Se tiver problemas:
1. Leia **README.md** completo
2. Confira **DIFFERENCES.md** para entender mudanças
3. Teste modelo no Python antes: `python main.py test`
