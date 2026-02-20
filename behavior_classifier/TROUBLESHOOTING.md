# 🔧 Troubleshooting - Behavior Classifier

Soluções para erros comuns de compilação e execução.

## ❌ Erro: "multiple definition of `vocabulary`"

### Sintomas
```
C:/path/ld.exe: sketch\constants.cpp.o:vocabulary.h:9:
multiple definition of `vocabulary';
sketch\behavior_classifier.ino.cpp.o:vocabulary.h:9:
first defined here
collect2.exe: error: ld returned 1 exit status
```

### Causa
O arquivo `vocabulary.h` estava sendo incluído em múltiplos arquivos (.ino e .cpp), criando múltiplas definições da mesma variável global.

### Solução ✅

**Opção 1: Usar versão atualizada (RECOMENDADO)**

O código já foi corrigido! O `vocabulary.h` agora usa `inline` (C++17) que permite múltiplas inclusões:

```cpp
// vocabulary.h (versão corrigida)
inline const int VOCAB_SIZE = 1101;
inline const char* vocabulary[] = { ... };
```

**Se você pegou uma versão antiga:**
1. Re-gere o vocabulário com a versão atualizada do Python:
   ```bash
   cd llm-v2
   python main.py export_vocab
   ```

2. Ou edite manualmente o `vocabulary.h`:
   ```cpp
   // Adicione 'inline' antes de cada definição:
   inline const int VOCAB_SIZE = 1101;
   inline const char* vocabulary[] = {
   ```

**Opção 2: Solução alternativa manual**

Se o `inline` não funcionar (compilador muito antigo):

1. **Renomeie `vocabulary.h` para `vocabulary.cpp`**
2. **Crie novo `vocabulary.h`:**
   ```cpp
   #ifndef VOCABULARY_H
   #define VOCABULARY_H

   extern const int VOCAB_SIZE;
   extern const char* vocabulary[];

   #endif
   ```
3. **Em `vocabulary.cpp`:**
   ```cpp
   #include "vocabulary.h"

   const int VOCAB_SIZE = 1101;
   const char* vocabulary[] = {
       // ... array completo ...
   };
   ```

### Verificação
Depois de aplicar a solução, compile novamente:
```
✅ Deve compilar sem erros
✅ Binário deve ter ~1.2-1.5MB
```

---

## ❌ Erro: "Model schema version mismatch"

### Sintomas
No Serial Monitor após upload:
```
Model schema version 3 not equal to supported version 4.
```

### Causa
Modelo foi treinado com versão diferente do TensorFlow Lite.

### Solução ✅
Re-gere o modelo com a versão atual:
```bash
cd llm-v2
python main.py run --model-type simple
```

Isso gera um novo `model_data.h` compatível.

---

## ❌ Erro: "AllocateTensors() failed"

### Sintomas
No Serial Monitor:
```
AllocateTensors() failed
```

### Causa
`kTensorArenaSize` muito pequeno para o modelo.

### Solução ✅

**Opção 1: Aumentar arena**
Edite `behavior_classifier.ino`:
```cpp
// Era:
constexpr int kTensorArenaSize = 64 * 1024;  // 64KB

// Mude para:
constexpr int kTensorArenaSize = 128 * 1024;  // 128KB
```

**Opção 2: Usar modelo mais leve**
```bash
cd llm-v2
python main.py run --model-type simple  # Mais leve
```

### Verificação
No Serial Monitor deve aparecer:
```
Model loaded successfully!
Tensor arena size: 131072 bytes
```

---

## ❌ Erro: "Didn't find op for builtin opcode 'DEQUANTIZE'"

### Sintomas
```
Didn't find op for builtin opcode 'DEQUANTIZE'
Failed to get registration from op code DEQUANTIZE
AllocateTensors() failed
```

### Causa
Modelo quantizado (INT8) precisa das operações `DEQUANTIZE` e `QUANTIZE` que não foram adicionadas ao resolver.

### Solução ✅
**JÁ CORRIGIDO na versão atual!** O código já inclui essas operações.

Se você tem uma versão antiga, adicione em `behavior_classifier.ino`:

```cpp
static tflite::MicroMutableOpResolver<8> resolver;  // Aumentar para 8

// Operações existentes...
if (resolver.AddFullyConnected() != kTfLiteOk) { return; }
// ...

// ADICIONAR estas duas operações para INT8 quantizado:
if (resolver.AddDequantize() != kTfLiteOk) {
    MicroPrintf("Failed to add Dequantize op");
    return;
}
if (resolver.AddQuantize() != kTfLiteOk) {
    MicroPrintf("Failed to add Quantize op");
    return;
}
```

---

## ❌ Erro: "Failed to add [Op] op"

### Sintomas
```
Failed to add Gather op
```

### Causa
Operação TFLite necessária não foi adicionada ao resolver.

### Solução ✅
Adicione a operação em `behavior_classifier.ino`, função `setup()`:

```cpp
static tflite::MicroMutableOpResolver<7> resolver;  // Aumentar número

// Adicionar operações existentes...
if (resolver.AddFullyConnected() != kTfLiteOk) { return; }
// ...

// Adicionar operação faltante:
if (resolver.AddGather() != kTfLiteOk) {
    MicroPrintf("Failed to add Gather op");
    return;
}
```

**Operações comuns:**
- `AddFullyConnected()` - Dense layers
- `AddSoftmax()` - Output layer
- `AddRelu()` - Activation
- `AddReduceMax()` - GlobalMaxPooling
- `AddGather()` - Embedding layer
- `AddReshape()` - Shape manipulation
- `AddMul()`, `AddAdd()` - Operações matemáticas

---

## ❌ Serial Monitor não mostra nada

### Sintomas
Upload funciona, mas Serial Monitor fica em branco.

### Checklist ✅
1. **Baud rate correto:**
   - Serial Monitor: 115200 baud
   - Código: `Serial.begin(115200);`

2. **Porta COM correta:**
   - Tools → Port → Selecione porta do ESP32

3. **Resetar ESP32:**
   - Pressione botão EN no ESP32
   - Ou desconecte/reconecte USB

4. **Cabo USB:**
   - Alguns cabos são apenas para carga
   - Use cabo com suporte a dados

5. **Driver USB:**
   - Instale driver CH340 ou CP2102
   - Verifique no Gerenciador de Dispositivos

---

## ❌ Modelo sempre retorna mesma classe

### Sintomas
Qualquer frase sempre retorna SAFE (ou WARNING/CRITICAL).

### Diagnóstico
Teste no Python primeiro:
```bash
cd llm-v2
python main.py test
```

**Se funciona no Python mas não no ESP32:**

### Solução ✅

1. **Re-exportar vocabulário:**
   ```bash
   python main.py export_vocab
   ```

2. **Verificar vocabulário:**
   Abra `vocabulary.h` e verifique se tem palavras reais:
   ```cpp
   inline const char* vocabulary[] = {
       "",      // 0
       "i",     // 1
       "you",   // 2
       // ... deve ter ~1100 palavras
   ```

3. **Re-compilar:**
   - Limpe build: Sketch → Clean Build
   - Compile novamente

**Se não funciona nem no Python:**
```bash
# Re-treinar modelo
cd llm-v2
python main.py run --model-type simple
```

---

## ❌ Compilação muito lenta

### Sintomas
Compilação demora 5-10 minutos.

### Causa
`model_data.h` tem ~2MB. É **normal** na primeira compilação!

### Observações ✅
- **Primeira compilação:** 5-10 min (normal!)
- **Compilações incrementais:** ~30 seg
- Mudanças em `.ino` ou `.cpp` → Compilação rápida
- Mudanças em `model_data.h` → Compilação lenta

**Dica:** Não modifique `model_data.h` durante desenvolvimento.

---

## ❌ Erro de memória ao compilar

### Sintomas
```
virtual memory exhausted: Cannot allocate memory
```

### Solução ✅

**No Windows:**
1. Feche programas pesados (Chrome, VSCode, etc.)
2. Aumente memória virtual (PageFile)

**No Linux:**
```bash
# Aumentar swap temporariamente
sudo fallocate -l 4G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

**Alternativa: Usar modelo menor**
```bash
cd llm-v2

# Reduzir vocabulário
# Edite .env:
MAX_WORDS=3000  # Era 5000
MAX_SEQUENCE_LENGTH=30  # Era 50

python main.py run --model-type simple
```

---

## ❌ Upload falha

### Sintomas
```
Failed to connect to ESP32: Timed out waiting for packet header
```

### Solução ✅

1. **Segurar BOOT durante upload:**
   - Clique em Upload
   - Quando aparecer "Connecting...", segure botão BOOT
   - Solte quando começar upload

2. **Verificar porta:**
   - Tools → Port → Porta correta
   - Desconecte/reconecte USB

3. **Tentar velocidade menor:**
   - Tools → Upload Speed → 115200 (ao invés de 921600)

4. **Resetar ESP32:**
   - Pressione EN
   - Tente upload novamente

---

## ❌ Crash/Reset durante inferência

### Sintomas
ESP32 reseta ao tentar classificar texto:
```
Guru Meditation Error: Core 1 panic'ed (LoadProhibited)
```

### Causa
Stack overflow ou acesso inválido de memória.

### Solução ✅

1. **Aumentar stack:**
   No início de `setup()`:
   ```cpp
   // Aumentar stack size
   xTaskCreatePinnedToCore(
       loop, "loop", 8192, NULL, 1, NULL, 1
   );
   ```

2. **Reduzir buffer:**
   Em `text_to_sequence()`:
   ```cpp
   // Era:
   char buffer[256];

   // Mude para:
   char buffer[128];  // Ou menos
   ```

3. **Usar modelo menor:**
   ```bash
   python main.py run --model-type simple
   ```

---

## ❌ Biblioteca TensorFlowLite_ESP32 não encontrada

### Sintomas
```
fatal error: tensorflow/lite/micro/micro_interpreter.h: No such file or directory
```

### Solução ✅

**Arduino IDE:**
```
1. Sketch → Include Library → Manage Libraries
2. Buscar: "TensorFlowLite_ESP32"
3. Instalar versão mais recente
4. Reiniciar Arduino IDE
```

**PlatformIO:**
Adicione ao `platformio.ini`:
```ini
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
```

**Verificar instalação:**
Compile código de teste:
```cpp
#include "tensorflow/lite/micro/micro_interpreter.h"

void setup() {
  Serial.println("TFLite OK!");
}
void loop() {}
```

---

## 🔍 Debug Avançado

### Ver uso de memória
No `setup()`, após `AllocateTensors()`:
```cpp
MicroPrintf("Arena used: %d bytes", interpreter->arena_used_bytes());
MicroPrintf("Free heap: %d bytes", ESP.getFreeHeap());
```

### Ver sequência processada
Em `classify()`, após `text_to_sequence()`:
```cpp
MicroPrintf("Sequence:");
for (int i = 0; i < 10; i++) {  // Primeiros 10
    MicroPrintf("  [%d] = %.0f", i, sequence[i]);
}
```

### Ver valores do tensor
Após `interpreter->Invoke()`:
```cpp
MicroPrintf("Output tensor:");
for (int i = 0; i < kNumClasses; i++) {
    if (output->type == kTfLiteInt8) {
        MicroPrintf("  [%d] = %d", i, output->data.int8[i]);
    } else {
        MicroPrintf("  [%d] = %.4f", i, output->data.f[i]);
    }
}
```

---

## 📞 Ainda com problemas?

Se nenhuma solução funcionou:

1. **Verifique versões:**
   - Arduino IDE: 1.8.x ou 2.x
   - ESP32 Core: 2.x ou 3.x
   - TensorFlowLite_ESP32: 1.0.0+

2. **Teste hello_world primeiro:**
   Se `hello_world` compila, `behavior_classifier` deve compilar também.

3. **Limpe e recompile:**
   ```
   Sketch → Clean Build
   Sketch → Verify/Compile
   ```

4. **Verifique arquivos:**
   - `model_data.h` existe e tem ~2MB
   - `vocabulary.h` existe e tem ~26KB
   - Todos `.h` e `.cpp` estão na mesma pasta

5. **Documentação:**
   - [README.md](README.md) - Documentação completa
   - [QUICKSTART.md](QUICKSTART.md) - Guia rápido
   - [DEPENDENCIES.md](DEPENDENCIES.md) - Sobre bibliotecas

---

**💡 Dica:** Mantenha logs de Serial Monitor para debug. Use `MicroPrintf` para mensagens.
