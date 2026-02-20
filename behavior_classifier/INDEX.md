# 📑 Índice de Arquivos - Behavior Classifier

## 📂 Estrutura do Projeto

```
behavior_classifier/
│
├── 🔧 CÓDIGO FONTE
│   ├── behavior_classifier.ino     # ⭐ Arquivo principal (setup + loop)
│   ├── constants.h                 # Definições de constantes
│   ├── constants.cpp               # Implementação das constantes
│   ├── output_handler.h            # Interface do handler de saída
│   └── output_handler.cpp          # Implementação do handler
│
├── 🤖 MODELO DE IA (Gerados automaticamente)
│   ├── model_data.h                # Modelo TFLite em array C (~2MB)
│   └── vocabulary.h                # Vocabulário de palavras (~25KB)
│
└── 📚 DOCUMENTAÇÃO
    ├── LEIA-ME.md                  # 🇧🇷 Início em português
    ├── QUICKSTART.md               # 🚀 Guia rápido (5 minutos)
    ├── README.md                   # 📖 Documentação completa
    ├── DEPENDENCIES.md             # 📦 Sobre bibliotecas
    ├── TROUBLESHOOTING.md          # 🔧 Soluções de problemas (NOVO!)
    ├── DIFFERENCES.md              # 🔄 Mudanças vs versão antiga
    ├── INTEGRATION_EXAMPLE.md      # 🔌 Exemplo com microfone + WiFi
    └── INDEX.md                    # 📑 Este arquivo
```

## 🎯 Por onde começar?

### Se você é INICIANTE:
```
1. LEIA-ME.md           ← Comece aqui (português)
2. QUICKSTART.md        ← Guia prático de 5 minutos
3. Compile e teste!
```

### Se você é INTERMEDIÁRIO:
```
1. QUICKSTART.md        ← Setup rápido
2. README.md            ← Entenda a arquitetura
3. Modifique output_handler.cpp para customizar saída
```

### Se você é AVANÇADO:
```
1. README.md            ← Arquitetura completa
2. DIFFERENCES.md       ← Entenda as mudanças técnicas
3. INTEGRATION_EXAMPLE.md  ← Integre com hardware real
4. Modifique behavior_classifier.ino conforme necessário
```

## 📄 Descrição de Cada Arquivo

### Código Fonte

#### `behavior_classifier.ino` (Principal)
**O que faz:**
- Setup do WiFi (opcional)
- Inicialização do modelo TensorFlow Lite
- Loop principal: lê Serial → classifica → exibe resultado
- Processamento de texto (tokenização)

**Quando editar:**
- Adicionar WiFi/MQTT
- Mudar configuração de I2S (microfone)
- Ajustar tensor arena size
- Adicionar novos sensores

**Tamanho:** ~150 linhas
**Complexidade:** ⭐⭐⭐ Média

---

#### `constants.h` + `constants.cpp`
**O que faz:**
- Define constantes do projeto:
  - `kSequenceLength` = 50 (tamanho do input)
  - `kNumClasses` = 3 (SAFE/WARNING/CRITICAL)
  - `kVocabSize` = tamanho do vocabulário
  - `kClassNames[]` = nomes das classes

**Quando editar:**
- Mudar número de classes
- Renomear classes
- Ajustar tamanho de sequência

**Tamanho:** ~30 linhas
**Complexidade:** ⭐ Fácil

---

#### `output_handler.h` + `output_handler.cpp`
**O que faz:**
- Recebe array de probabilidades [safe, warning, critical]
- Exibe resultados formatados no Serial
- Determina classe predita (maior probabilidade)
- Mostra marcadores: [OK], [!], [!!!]

**Quando editar:**
- Mudar formato de saída
- Adicionar LED RGB
- Enviar para display OLED
- Salvar em SD card

**Tamanho:** ~50 linhas
**Complexidade:** ⭐ Fácil
**⚡ Mais customizado pelos usuários**

---

### Modelo de IA

#### `model_data.h` (⚠️ NÃO EDITE)
**O que faz:**
- Contém o modelo TensorFlow Lite em formato de array C
- Gerado por: `python main.py export_vocab`

**Tamanho:** ~2 MB (2 milhões de linhas!)
**Quando re-gerar:**
- Após treinar novo modelo
- Após mudar arquitetura
- Após ajustar hiperparâmetros

```cpp
// Exemplo de conteúdo:
const unsigned char g_model[] = {
  0x1c, 0x00, 0x00, 0x00, 0x54, 0x46, 0x4c, 0x33, ...
};
const unsigned int g_model_len = 647123;
```

---

#### `vocabulary.h` (⚠️ NÃO EDITE)
**O que faz:**
- Mapeamento palavra → índice
- Usado para converter texto em números
- Gerado por: `python main.py export_vocab`

**Tamanho:** ~25 KB
**Quando re-gerar:**
- Após treinar com novo dataset
- Após mudar `MAX_WORDS` no Python

```cpp
// Exemplo de conteúdo:
const int VOCAB_SIZE = 1127;
const char* vocabulary[] = {
  "",       // 0 (padding)
  "i",      // 1
  "you",    // 2
  "the",    // 3
  ...
};
```

---

### Documentação

#### `LEIA-ME.md` 🇧🇷
**Para quem:** Iniciantes (português)
**Conteúdo:**
- Introdução ao projeto
- O que o código faz
- Como começar em 5 minutos
- Problemas comuns
- Próximos passos

**Tamanho:** ~150 linhas
**Tempo de leitura:** 5 minutos

---

#### `QUICKSTART.md` 🚀
**Para quem:** Qualquer pessoa que quer testar rápido
**Conteúdo:**
- Setup em 5 minutos
- Comandos essenciais
- Frases de teste
- Troubleshooting rápido
- Checklist de sucesso

**Tamanho:** ~200 linhas
**Tempo de leitura:** 3 minutos

---

#### `README.md` 📖
**Para quem:** Desenvolvedores que querem entender tudo
**Conteúdo:**
- Arquitetura completa
- Estrutura de arquivos
- Pré-requisitos detalhados
- Compilação passo-a-passo
- Troubleshooting completo
- Otimizações
- Debugging
- Referências

**Tamanho:** ~400 linhas
**Tempo de leitura:** 15 minutos

---

#### `DEPENDENCIES.md` 📦
**Para quem:** Quem está confuso sobre bibliotecas
**Conteúdo:**
- Explicação sobre TensorFlow Lite Micro
- De onde vêm os headers
- Como verificar se tem a biblioteca
- Como instalar (se necessário)
- Por que não precisa instalar nada se hello_world funcionou
- FAQ sobre dependências

**Tamanho:** ~200 linhas
**Tempo de leitura:** 5 minutos

---

#### `DIFFERENCES.md` 🔄
**Para quem:** Desenvolvedores que tentaram a versão antiga
**Conteúdo:**
- Comparação lado-a-lado
- Por que mudamos cada parte
- Problemas resolvidos
- Lições aprendidas
- Tabela comparativa

**Tamanho:** ~300 linhas
**Tempo de leitura:** 10 minutos

---

#### `INTEGRATION_EXAMPLE.md` 🔌
**Para quem:** Desenvolvedores avançados
**Conteúdo:**
- Integração com microfone I2S
- Google Speech-to-Text API
- Envio de alertas MQTT
- Display OLED
- SD card logging
- Código completo funcional

**Tamanho:** ~500 linhas
**Tempo de leitura:** 20 minutos

---

#### `INDEX.md` 📑
**Para quem:** Você agora! 😊
**Conteúdo:** Este arquivo que explica todos os outros

---

## 🎓 Roteiro de Aprendizado

### Dia 1: Primeiros Passos
```
1. Leia LEIA-ME.md (5 min)
2. Siga QUICKSTART.md (10 min)
3. Teste no Serial Monitor (5 min)
✅ Resultado: Código funcionando no ESP32
```

### Dia 2: Entendimento
```
1. Leia README.md completo (15 min)
2. Explore behavior_classifier.ino (30 min)
3. Modifique output_handler.cpp (15 min)
✅ Resultado: Entende a arquitetura
```

### Dia 3: Customização
```
1. Adicione LED de status (30 min)
2. Mude formato de saída (15 min)
3. Ajuste tensor arena se necessário (5 min)
✅ Resultado: Código customizado
```

### Dia 4: Integração
```
1. Leia INTEGRATION_EXAMPLE.md (20 min)
2. Conecte microfone I2S (1 hora)
3. Configure Google Speech-to-Text (30 min)
✅ Resultado: Sistema completo funcionando
```

## 📊 Tamanho dos Arquivos

| Arquivo | Tamanho | Editar? |
|---------|---------|---------|
| behavior_classifier.ino | ~6 KB | ✅ Sim |
| constants.h/cpp | ~1 KB | ✅ Às vezes |
| output_handler.h/cpp | ~2 KB | ✅ Frequente |
| model_data.h | ~2 MB | ❌ NUNCA |
| vocabulary.h | ~25 KB | ❌ NUNCA |
| LEIA-ME.md | ~5 KB | 📖 Ler |
| QUICKSTART.md | ~7 KB | 📖 Ler |
| README.md | ~15 KB | 📖 Ler |
| DEPENDENCIES.md | ~6 KB | 📖 Ler |
| DIFFERENCES.md | ~12 KB | 📖 Ler |
| INTEGRATION_EXAMPLE.md | ~20 KB | 📖 Ler |

**Total código:** ~2.03 MB
**Total documentação:** ~66 KB

## 🎯 Fluxo de Desenvolvimento

```
┌─────────────────┐
│ Treinar Modelo  │ python main.py run
│    (Python)     │
└────────┬────────┘
         │
         │ Gera: model_data.h + vocabulary.h
         v
┌─────────────────┐
│ Copiar para     │ Arquivos já estão em behavior_classifier/
│ behavior_       │
│ classifier/     │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Abrir .ino no   │ Arduino IDE
│ Arduino IDE     │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Compilar        │ Verify → Upload
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Testar no       │ Serial Monitor (115200 baud)
│ Serial Monitor  │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Customizar      │ Editar output_handler.cpp
│ Saída           │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Integrar        │ Adicionar I2S, WiFi, MQTT
│ Hardware        │
└────────┬────────┘
         │
         v
┌─────────────────┐
│ Sistema Pronto! │ 🎉
└─────────────────┘
```

## 🔍 Busca Rápida

**Quero:**
- **Começar rápido** → [QUICKSTART.md](QUICKSTART.md)
- **Resolver erros** → [TROUBLESHOOTING.md](TROUBLESHOOTING.md) ⭐ NOVO
- **Entender tudo** → [README.md](README.md)
- **Saber sobre libs** → [DEPENDENCIES.md](DEPENDENCIES.md)
- **Ver mudanças** → [DIFFERENCES.md](DIFFERENCES.md)
- **Integrar mic** → [INTEGRATION_EXAMPLE.md](INTEGRATION_EXAMPLE.md)
- **Ler em PT-BR** → [LEIA-ME.md](LEIA-ME.md)
- **Mudar saída** → `output_handler.cpp`
- **Ajustar RAM** → `behavior_classifier.ino` (kTensorArenaSize)
- **Treinar novo modelo** → `llm-v2/main.py`

---

**✨ Todos os arquivos estão prontos e documentados!**

Criado para o Projeto Jair - Monitoramento de Pacientes com Demência
