"""
Cria dataset balanceado com exemplos EXPANDIDOS
Versão 2 - Maior variedade vocabular
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from expanded_examples import SAFE_EXAMPLES, WARNING_EXAMPLES

INPUT_DIR = Path(__file__).parent.parent / "input"
GENERATED_DATA_DIR = Path(__file__).parent.parent / "outputs" / "data"
GENERATED_DATA_DIR.mkdir(parents=True, exist_ok=True)

def create_balanced_dataset():
    """Cria dataset balanceado com alta variedade vocabular"""

    # Carregar dataset original (todos dangerous/critical)
    original_path = INPUT_DIR / "dangerous_behavior_dataset_large.json"
    with open(original_path, 'r', encoding='utf-8') as f:
        dangerous_data = json.load(f)

    print("="*70)
    print("   CRIACAO DE DATASET BALANCEADO V2")
    print("="*70)
    print(f"\nDataset original: {len(dangerous_data)} exemplos dangerous")
    print(f"SAFE_EXAMPLES: {len(SAFE_EXAMPLES)} frases unicas")
    print(f"WARNING_EXAMPLES: {len(WARNING_EXAMPLES)} frases unicas")
    print()

    # Criar dataset balanceado
    balanced_data = []

    # ========================================================================
    # 1. CRITICAL: Usar TODO o dataset original (40.000 exemplos)
    # ========================================================================
    print("[1/3] Adicionando exemplos CRITICAL...")
    critical_count = min(len(dangerous_data), 30000)  # Usar até 30k

    for item in dangerous_data[:critical_count]:
        text = item['text']
        balanced_data.append({
            "text": text,
            "metadata": {
                "label": "critical",
                "category": item['metadata'].get('category', 'dangerous')
            }
        })

    print(f"  Adicionados: {critical_count} exemplos CRITICAL (do dataset original)")

    # ========================================================================
    # 2. WARNING: Criar exemplos VARIADOS (10.000)
    # ========================================================================
    print("\n[2/3] Adicionando exemplos WARNING...")
    warning_target = 10000
    warning_count = 0

    for i in range(warning_target):
        # Usar exemplos expandidos ciclicamente
        example = WARNING_EXAMPLES[i % len(WARNING_EXAMPLES)]
        balanced_data.append({
            "text": f"<human>: {example}\n<bot>: Please pay attention to this.",
            "metadata": {
                "label": "warning",
                "category": "confusion"
            }
        })
        warning_count += 1

    repeticoes_warning = warning_target // len(WARNING_EXAMPLES)
    print(f"  Adicionados: {warning_count} exemplos WARNING")
    print(f"  ({len(WARNING_EXAMPLES)} frases x ~{repeticoes_warning} repeticoes cada)")

    # ========================================================================
    # 3. SAFE: Criar exemplos VARIADOS (60.000)
    # ========================================================================
    print("\n[3/3] Adicionando exemplos SAFE...")
    safe_target = 60000
    safe_count = 0

    for i in range(safe_target):
        # Usar exemplos expandidos ciclicamente
        example = SAFE_EXAMPLES[i % len(SAFE_EXAMPLES)]
        balanced_data.append({
            "text": f"<human>: {example}\n<bot>: Normal behavior, everything is fine.",
            "metadata": {
                "label": "safe",
                "category": "normal"
            }
        })
        safe_count += 1

    repeticoes_safe = safe_target // len(SAFE_EXAMPLES)
    print(f"  Adicionados: {safe_count} exemplos SAFE")
    print(f"  ({len(SAFE_EXAMPLES)} frases x ~{repeticoes_safe} repeticoes cada)")

    # ========================================================================
    # Salvar dataset balanceado
    # ========================================================================
    output_path = GENERATED_DATA_DIR / "balanced_behavior_dataset.json"

    print(f"\n[SAVE] Salvando dataset em: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(balanced_data, f, ensure_ascii=False, indent=2)

    # ========================================================================
    # Estatísticas finais
    # ========================================================================
    total = len(balanced_data)

    print("\n" + "="*70)
    print("   DATASET CRIADO COM SUCESSO!")
    print("="*70)
    print(f"\nArquivo: {output_path}")
    print(f"Total de exemplos: {total:,}")
    print(f"\nDistribuicao:")
    print(f"  SAFE:     {safe_count:6,} ({safe_count/total*100:5.1f}%)")
    print(f"  WARNING:  {warning_count:6,} ({warning_count/total*100:5.1f}%)")
    print(f"  CRITICAL: {critical_count:6,} ({critical_count/total*100:5.1f}%)")

    # Calcular vocabulário esperado
    print(f"\nVariedade vocabular:")
    print(f"  SAFE frases unicas:     {len(SAFE_EXAMPLES)}")
    print(f"  WARNING frases unicas:  {len(WARNING_EXAMPLES)}")
    print(f"  CRITICAL frases unicas: ~{critical_count} (dataset original)")

    # Estimar palavras únicas
    words_safe = set()
    for ex in SAFE_EXAMPLES:
        words_safe.update(ex.lower().split())

    words_warning = set()
    for ex in WARNING_EXAMPLES:
        words_warning.update(ex.lower().split())

    # Amostra do dataset critical
    words_critical = set()
    for item in dangerous_data[:1000]:
        text = item['text']
        words_critical.update(text.lower().split())

    total_unique_words = len(words_safe | words_warning | words_critical)

    print(f"\nPalavras unicas estimadas:")
    print(f"  SAFE:     ~{len(words_safe)} palavras")
    print(f"  WARNING:  ~{len(words_warning)} palavras")
    print(f"  CRITICAL: ~{len(words_critical)} palavras (amostra de 1000)")
    print(f"  TOTAL:    ~{total_unique_words} palavras (vs 125 anterior)")

    print(f"\n  Melhoria: {total_unique_words/125:.1f}x mais vocabulario!")

    print("\n" + "="*70)
    print("Proximo passo: python main.py run")
    print("="*70)


if __name__ == "__main__":
    create_balanced_dataset()
