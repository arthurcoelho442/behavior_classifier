# 📦 Sobre Dependências - Behavior Classifier

## ✅ Boa Notícia!

Se você já compilou o exemplo **`hello_world`** com sucesso, você **NÃO precisa instalar NADA mais** para compilar o `behavior_classifier`!

## 🤔 Por quê?

O `behavior_classifier` foi criado baseado **exatamente na mesma estrutura** do `hello_world`. Ambos usam:

- ✅ Mesmos includes do TensorFlow Lite Micro
- ✅ Mesma arquitetura de código
- ✅ Mesmas operações TFLite (FullyConnected, Softmax, etc.)
- ✅ Mesmo padrão de organização

**Código:**
```cpp
// behavior_classifier.ino e hello_world.ino usam os MESMOS includes:
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
```

## 🔍 De onde vêm os headers do TensorFlow?

Quando você compila um sketch Arduino/ESP-IDF que usa:
```cpp
#include "tensorflow/lite/micro/..."
```

O compilador procura esses arquivos em **três lugares**:

### 1️⃣ Biblioteca Arduino instalada
Se você instalou `TensorFlowLite_ESP32` via Library Manager, os headers estão em:
```
~/Documents/Arduino/libraries/TensorFlowLite_ESP32/
```

### 2️⃣ ESP-IDF nativo
Se você usa ESP-IDF diretamente, TFLite Micro já vem incluído:
```
$IDF_PATH/components/esp-tflite-micro/
```

### 3️⃣ PlatformIO lib_deps
Se configurou no `platformio.ini`:
```ini
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
```

## 🎯 Regra Simples

```
hello_world compila? → behavior_classifier vai compilar!
hello_world não compila? → Instale a biblioteca TFLite primeiro
```

## 📋 Como verificar se você tem a biblioteca?

### No Arduino IDE:
1. Sketch → Include Library → Manage Libraries
2. Busque: "TensorFlowLite"
3. Se aparecer "TensorFlowLite_ESP32" **INSTALLED** → ✅ Tem!
4. Se não aparecer instalado → ❌ Precisa instalar

### No ESP-IDF:
```bash
# Verifique se o componente existe
ls $IDF_PATH/components/esp-tflite-micro

# Se retornar o caminho → ✅ Tem!
# Se retornar "No such file" → ❌ Precisa adicionar
```

### No PlatformIO:
```bash
# Verifique o platformio.ini
cat platformio.ini | grep -i tensorflow

# Se retornar algo → ✅ Configurado!
# Se não retornar nada → ❌ Precisa adicionar lib_deps
```

## 🛠️ Como instalar (se necessário)

### Arduino IDE
```
1. Sketch → Include Library → Manage Libraries
2. Buscar: "TensorFlowLite_ESP32"
3. Instalar versão mais recente (ex: 1.0.0)
```

### PlatformIO
Adicione no `platformio.ini`:
```ini
[env:esp32dev]
platform = espressif32
board = esp32dev
framework = arduino
lib_deps =
    tanakamasayuki/TensorFlowLite_ESP32@^1.0.0
```

### ESP-IDF
Clone o repositório oficial:
```bash
cd $IDF_PATH/components
git clone https://github.com/espressif/esp-tflite-micro.git
```

## 🔬 Teste Rápido

Para verificar se tudo está OK, compile este código mínimo:

```cpp
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

void setup() {
  Serial.begin(115200);
  Serial.println("TFLite headers found!");
}

void loop() {}
```

**Compila sem erro?** → ✅ Tudo pronto!
**Erro "No such file or directory"?** → ❌ Instale a biblioteca

## ❓ FAQ

### P: Preciso baixar arquivos do TensorFlow manualmente?
**R:** Não! A biblioteca `TensorFlowLite_ESP32` já inclui tudo.

### P: Os arquivos .h estão incluídos no projeto?
**R:** Não. Os `.h` do TensorFlow vêm da biblioteca instalada. Apenas nossos arquivos (`constants.h`, `model_data.h`, etc.) estão no projeto.

### P: Por que o hello_world compilou sem eu instalar nada?
**R:** Provavelmente você já tinha a biblioteca instalada de outro projeto, ou está usando ESP-IDF que já inclui TFLite.

### P: Posso copiar os arquivos do TensorFlow para o projeto?
**R:** Tecnicamente sim, mas **não é recomendado**. A biblioteca tem centenas de arquivos. É melhor usar a instalação padrão.

### P: Qual versão da biblioteca devo usar?
**R:** Use a mesma versão que funcionou com o `hello_world`. Geralmente a mais recente (1.0.0+).

## 📊 Comparação de Tamanhos

| Componente | Tamanho |
|------------|---------|
| **Nossos arquivos** | ~2.03 MB |
| - behavior_classifier.ino | 6 KB |
| - model_data.h | 2 MB |
| - vocabulary.h | 26 KB |
| - constants + output_handler | 3 KB |
| **Biblioteca TFLite_ESP32** | ~15 MB |
| - Headers (.h) | 5 MB |
| - Source (.cpp) | 10 MB |
| **Total no binário ESP32** | ~1.2-1.5 MB |

**Nota:** O binário final é compactado e otimizado. Não é a soma dos tamanhos!

## 🎓 Conclusão

**TL;DR:**
```
Se hello_world compila → behavior_classifier compila
Mesma estrutura → Mesmas dependências → Mesmo resultado!
```

**Não complica!** 😊

---

**Criado para o Projeto Jair**
Adaptado do exemplo oficial TensorFlow Lite Micro "Hello World"
