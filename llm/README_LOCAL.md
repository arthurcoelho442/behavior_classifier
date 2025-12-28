# 🖥️ Desenvolvimento Local (Sem GPU)

## ⚠️ Limitação Importante

O **Unsloth requer GPU NVIDIA** para funcionar. Não é possível treinar o modelo localmente sem GPU.

## 💡 Soluções

### Opção 1: Google Colab (Recomendado) ✅

Use o **Google Colab** que oferece GPU gratuita (Tesla T4):

1. Acesse: https://colab.research.google.com
2. Faça upload do `finetuning2.ipynb`
3. Faça upload do `data/dangerous_behavior_dataset_large.json`
4. Runtime → Change runtime type → GPU
5. Execute as células sequencialmente

### Opção 2: Desenvolvimento Local (Sem Treinar)

Você pode trabalhar localmente no código sem treinar:

```bash
# Instalar apenas dependências básicas (sem Unsloth)
pip install torch transformers datasets python-dotenv matplotlib

# Editar código
# Testar lógica (sem treinar)
# Fazer commit
```

### Opção 3: Usar Modelo Já Treinado

Se você treinou o modelo no Colab:

1. No Colab, após treinar, fazer download da pasta `outputs/behavior_model_finetuned/`
2. Colocar localmente em `llm/outputs/behavior_model_finetuned/`
3. Executar inferência localmente:

```bash
python main.py test    # Testar modelo
python main.py infer "I don't know where I am"  # Inferência
```

## 🔧 Instalação Local Mínima

```bash
# Dependências básicas (sem Unsloth)
pip install torch transformers datasets python-dotenv matplotlib numpy tqdm

# NÃO instalar Unsloth localmente (só funciona com GPU)
```

## 📝 Workflow Recomendado

1. **Desenvolvimento local**: Editar código Python
2. **Treinar no Colab**: Upload dos arquivos, treinar com GPU
3. **Testar local**: Download do modelo treinado, inferência local

## ❓ FAQ

**P: Posso treinar sem GPU?**
R: Não. O Unsloth requer GPU NVIDIA obrigatoriamente.

**P: Posso usar CPU?**
R: Apenas para inferência com modelo já treinado, não para treinar.

**P: Quanto custa o Colab?**
R: Gratuito com limitações. GPU gratuita (Tesla T4) é suficiente para este projeto.

**P: Posso usar AMD GPU?**
R: Não. Unsloth requer GPU NVIDIA com CUDA.
