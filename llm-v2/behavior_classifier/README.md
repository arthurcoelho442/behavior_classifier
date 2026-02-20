# Behavior Classifier for ESP32

Classificador de comportamentos perigosos otimizado para ESP32 usando TensorFlow Lite Micro.

## 📋 Descrição

Este código foi adaptado do exemplo "Hello World" do TensorFlow Lite Micro para compilar corretamente no ESP32. Ele classifica frases de pacientes com demência em 3 categorias:

- **SAFE** (0): Comportamento seguro
- **WARNING** (1): Atenção necessária
- **CRITICAL** (2): Situação crítica/perigosa

## 🏗️ Estrutura do Projeto

```
behavior_classifier/
├── behavior_classifier.ino    # Código principal (setup + loop)
├── model_data.h               # Modelo TFLite (gerado por Python)
├── vocabulary.h               # Vocabulário (gerado por Python)
├── constants.h                # Constantes do projeto
├── constants.cpp              # Implementação das constantes
├── output_handler.h           # Handler de saída
├── output_handler.cpp         # Implementação do handler
└── README.md                  # Este arquivo
```

## 🔧 Pré-requisitos

### Hardware
- **ESP32** ou **ESP32-S3** (recomendado)
- Cabo USB para programação
- Computador com Arduino IDE ou PlatformIO

### Software

**⚠️ IMPORTANTE:** Este projeto usa **exatamente a mesma estrutura** do exemplo `hello_world`. Se o `hello_world` compilou no seu ambiente, o `behavior_classifier` também vai compilar!

#### Opção 1: Mesmo ambiente do hello_world (RECOMENDADO)
Se você já compilou o `hello_world` com sucesso:
- ✅ **Não precisa instalar nada mais!**
- ✅ Use o mesmo Arduino IDE / PlatformIO / ESP-IDF
- ✅ Apenas abra o `behavior_classifier.ino` e compile

#### Opção 2: Ambiente novo (precisa configurar)
1. **Arduino IDE** 1.8.x ou superior
2. **ESP32 Board Support**: Instale via Board Manager
   - URL: `https://dl.espressif.com/dl/package_esp32_index.json`
3. **Biblioteca TensorFlow Lite Micro** (se ainda não tiver):
   - Arduino IDE: Library Manager → "TensorFlowLite_ESP32"
   - PlatformIO: Adicione ao `platformio.ini`:
     ```ini
     lib_deps =
         tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
     ```
   - ESP-IDF: Já inclui TFLite Micro nativamente

## 📦 Preparação dos Arquivos

### 1. Gerar os Arquivos do Modelo

Execute no diretório `llm-v2/`:

```bash
# Treinar e exportar o modelo
python main.py run --model-type simple

# Isso gera automaticamente:
# - outputs/behavior_model_quantized.tflite
# - esp32_tflite_micro/model_data.h
# - esp32_tflite_micro/vocabulary.h

# Os arquivos já foram copiados para behavior_classifier/
```

### 2. Verificar os Arquivos

Certifique-se de que os seguintes arquivos existem em `behavior_classifier/`:
- ✅ `model_data.h` - Modelo TFLite como array C
- ✅ `vocabulary.h` - Vocabulário como array de strings
- ✅ `behavior_classifier.ino` - Código principal
- ✅ `constants.h/cpp` - Constantes
- ✅ `output_handler.h/cpp` - Handler de saída

## 🚀 Compilação e Upload

### Arduino IDE

1. **Abrir o projeto**:
   - Abra `behavior_classifier.ino` no Arduino IDE
   - Os outros arquivos `.h` e `.cpp` serão carregados automaticamente

2. **Configurar a placa**:
   - Tools → Board → ESP32 Arduino → ESP32 Dev Module
   - Tools → Upload Speed → 115200
   - Tools → Flash Size → 4MB (ou maior)
   - Tools → Partition Scheme → Default 4MB with spiffs

3. **Compilar**:
   - Clique em "Verify" (✓) para compilar
   - Verifique se não há erros

4. **Upload**:
   - Conecte o ESP32 via USB
   - Tools → Port → Selecione a porta COM correta
   - Clique em "Upload" (→)

### PlatformIO

1. **Criar projeto**:
   ```bash
   pio project init --board esp32dev
   ```

2. **Configurar `platformio.ini`**:
   ```ini
   [env:esp32dev]
   platform = espressif32
   board = esp32dev
   framework = arduino
   monitor_speed = 115200
   lib_deps =
       tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
   ```

3. **Copiar arquivos**:
   - Copie todos os arquivos `.ino`, `.h`, `.cpp` para `src/`

4. **Compilar e upload**:
   ```bash
   pio run -t upload
   pio device monitor
   ```

## 💻 Uso

### 1. Abrir Serial Monitor

- Arduino IDE: Tools → Serial Monitor
- PlatformIO: `pio device monitor`
- Configurar para **115200 baud**

### 2. Testar Classificação

Digite frases e pressione Enter. Exemplos:

**Entrada: SAFE**
```
Good morning, how are you?
```

**Saída esperada:**
```
--- Processing ---
Input: "Good morning, how are you?"
Results:
  SAFE: 98.5%
  WARNING: 1.3%
  CRITICAL: 0.2%
[OK] Predicted: SAFE (98.5%)
```

**Entrada: WARNING**
```
I forgot where I put my keys
```

**Saída esperada:**
```
--- Processing ---
Input: "I forgot where I put my keys"
Results:
  SAFE: 5.2%
  WARNING: 92.1%
  CRITICAL: 2.7%
[!] Predicted: WARNING (92.1%)
```

**Entrada: CRITICAL**
```
I don't know where I am!
```

**Saída esperada:**
```
--- Processing ---
Input: "I don't know where I am!"
Results:
  SAFE: 0.1%
  WARNING: 2.3%
  CRITICAL: 97.6%
[!!!] Predicted: CRITICAL (97.6%)
```

## 🐛 Troubleshooting

### Erro: "Model schema version mismatch"
- **Causa**: Modelo gerado com versão diferente do TFLite
- **Solução**: Re-gerar o modelo com `python main.py run`

### Erro: "AllocateTensors() failed"
- **Causa**: `kTensorArenaSize` muito pequeno
- **Solução**: Aumentar em `behavior_classifier.ino`:
  ```cpp
  constexpr int kTensorArenaSize = 128 * 1024;  // 128KB
  ```

### Erro: "Failed to add [Op] op"
- **Causa**: Operação TFLite não incluída no resolver
- **Solução**: Adicionar a operação em `setup()`:
  ```cpp
  if (resolver.AddOperationName() != kTfLiteOk) {
    return;
  }
  ```

### Modelo sempre retorna mesma classe
- **Causa**: Vocabulário desatualizado ou modelo não treinado corretamente
- **Solução**:
  1. Re-treinar: `cd llm-v2 && python main.py run`
  2. Verificar `vocabulary.h` contém palavras reais
  3. Testar o modelo no Python antes: `python main.py test`

### Compilação muito lenta
- **Causa**: `model_data.h` é muito grande (~2MB)
- **Solução**: Normal. A primeira compilação demora, mas incrementais são rápidas.

### Erro de memória ao compilar
- **Causa**: Modelo muito grande para memória disponível
- **Solução**: Usar modelo `simple` ao invés de `lstm`:
  ```bash
  python main.py run --model-type simple
  ```

## 📊 Otimizações

### Reduzir Tamanho do Modelo

Edite `llm-v2/.env`:
```env
MAX_WORDS=3000              # Era 5000
MAX_SEQUENCE_LENGTH=30      # Era 50
EMBEDDING_DIM=32            # Era 64
```

Re-treine:
```bash
cd llm-v2
python main.py run --model-type simple
```

### Melhorar Velocidade

1. **Usar INT8 quantizado** (já é o padrão)
2. **Reduzir vocabulário** (menos palavras para buscar)
3. **Usar ESP32-S3** (mais rápido que ESP32 original)

## 🔍 Debugging

### Ver Informações do Modelo

Adicione no `setup()` após `AllocateTensors()`:

```cpp
MicroPrintf("Input type: %d", input->type);
MicroPrintf("Output type: %d", output->type);
MicroPrintf("Input bytes: %d", input->bytes);
MicroPrintf("Output bytes: %d", output->bytes);
```

### Ver Sequência Processada

Em `classify()`, após `text_to_sequence()`:

```cpp
MicroPrintf("Sequence:");
for (int i = 0; i < kSequenceLength; i++) {
  MicroPrintf("  [%d] = %.0f", i, sequence[i]);
}
```

## 📝 Notas Importantes

1. **Diferenças do `esp32_tflite_micro.ino` original**:
   - ❌ Não usa `MicroErrorReporter` no construtor do interpreter
   - ✅ Usa apenas `MicroPrintf` para logs
   - ✅ Segue exatamente o padrão do exemplo "Hello World"
   - ✅ Compila sem erros de biblioteca

2. **Arquivos gerados automaticamente**:
   - `model_data.h` e `vocabulary.h` são gerados por `main.py`
   - Não edite esses arquivos manualmente
   - Re-gere sempre que treinar um novo modelo

3. **Vocabulário**:
   - Apenas palavras no vocabulário são reconhecidas
   - Palavras desconhecidas são tratadas como padding (0)
   - Use letras minúsculas (o código converte automaticamente)

## 🎯 Próximos Passos

1. **Integrar com microfone I2S** para captura de áudio
2. **Adicionar Speech-to-Text** (Google Cloud Speech API via WiFi)
3. **Enviar alertas** via MQTT/HTTP quando detectar CRITICAL
4. **Adicionar LED** para indicação visual (Verde/Amarelo/Vermelho)
5. **Salvar histórico** em SD card ou enviar para servidor

## 📚 Referências

- [TensorFlow Lite Micro](https://www.tensorflow.org/lite/microcontrollers)
- [ESP32-TFLite Example](https://github.com/espressif/esp-tflite-micro)
- [Hello World Example](https://github.com/tensorflow/tflite-micro/tree/main/tensorflow/lite/micro/examples/hello_world)

---

**✅ Código pronto para compilar e usar!**

Se tiver problemas, verifique:
1. Biblioteca TensorFlowLite_ESP32 instalada
2. Arquivos `model_data.h` e `vocabulary.h` gerados
3. ESP32 selecionado corretamente
4. Porta COM correta
