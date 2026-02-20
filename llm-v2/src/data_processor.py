"""
Processador de dataset - Converte formato LLM para classificação
"""
import json
import re
import pickle
from pathlib import Path
from typing import List, Tuple, Dict
import numpy as np

from src.config import (
    DATASET_PATH, PROCESSED_DATA_DIR,
    MAX_WORDS, MAX_SEQUENCE_LENGTH
)


class DataProcessor:
    """Processa dataset de comportamentos para classificação"""

    # Palavras-chave para classificação
    CRITICAL_KEYWORDS = [
        # Desorientação severa
        "don't know where", "where am i", "where i am", "lost", "can't find",
        "help me", "i'm lost", "im lost",

        # Paranoia/Agressão
        "who are you", "get out", "stranger", "thief", "intruder",

        # Medicação perigosa
        "take medicine again", "already took", "overdose", "take.*again",
        "took.*medicine.*already", "did i take",

        # Risco de fuga
        "go outside alone", "leave alone", "run away", "escape",
        "can.*go.*alone", "going alone"
    ]

    WARNING_KEYWORDS = [
        # Esquecimento/Confusão
        "forgot", "don't remember", "confused", "can't remember",

        # Medicação (aviso)
        "medicine", "pills", "medication", "need.*pills",

        # Desconforto
        "feel sick", "pain", "hurt",

        # Recusa/Negação
        "don't want", "don't need", "scared", "worried", "anxious"
    ]

    # Padrões regex críticos
    CRITICAL_PATTERNS = [
        r"\bdon'?t know where\b",
        r"\bwhere (am|is) i\b",
        r"\b(help|i'?m) lost\b",
        r"\bwho are you\b",
        r"\bget out\b",
        r"\b(go|going) (outside )?alone\b",
    ]

    WARNING_PATTERNS = [
        r"\bforgot\b",
        r"\bdon'?t remember\b",
        r"\bmedicine\b",
        r"\bpills?\b",
    ]

    def __init__(self):
        self.word_index = None
        self.texts = []
        self.labels = []

    def classify_text(self, text: str) -> int:
        """
        Classifica texto em:
        0 = safe (seguro)
        1 = warning (aviso/atenção)
        2 = critical (crítico/perigo)
        """
        text_lower = text.lower()

        # [1] Verificar padrões regex críticos (mais preciso)
        for pattern in self.CRITICAL_PATTERNS:
            if re.search(pattern, text_lower):
                return 2  # critical

        # [2] Verificar palavras-chave críticas
        for keyword in self.CRITICAL_KEYWORDS:
            if keyword in text_lower:
                return 2  # critical

        # [3] Verificar padrões regex de aviso
        for pattern in self.WARNING_PATTERNS:
            if re.search(pattern, text_lower):
                return 1  # warning

        # [4] Verificar palavras-chave de aviso
        for keyword in self.WARNING_KEYWORDS:
            if keyword in text_lower:
                return 1  # warning

        # [5] Padrões adicionais de warning
        if re.search(r"\b(don't|dont|can't|cant)\b", text_lower):
            return 1  # warning

        return 0  # safe

    def extract_human_utterance(self, text: str) -> str:
        """Extrai apenas a fala do paciente (<human>)"""
        # Formato esperado: "<human>: texto aqui\n<bot>: resposta"
        match = re.search(r"<human>:\s*(.+?)(?:\n|$)", text, re.IGNORECASE)
        if match:
            return match.group(1).strip()
        return text.strip()

    def load_and_process_dataset(self, dataset_path: Path = DATASET_PATH) -> Tuple[List[str], List[int]]:
        """
        Carrega dataset original e processa para classificação

        Returns:
            texts: Lista de frases do paciente
            labels: Lista de classes (0, 1, ou 2)
        """
        print(f"\n[1/3] Carregando dataset de: {dataset_path}")

        with open(dataset_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        print(f"  Total de exemplos: {len(data)}")

        texts = []
        labels = []

        print("\n[2/3] Processando e classificando textos...")
        for i, item in enumerate(data):
            # Extrair fala do paciente
            full_text = item.get("text", "")
            utterance = self.extract_human_utterance(full_text)

            if not utterance:
                continue

            # Usar label do dataset se disponível (dataset balanceado)
            # Senão, classificar com keywords (dataset original)
            metadata = item.get("metadata", {})
            dataset_label = metadata.get("label", None)

            if dataset_label:
                # Converter label string para int
                label_map = {"safe": 0, "warning": 1, "critical": 2}
                label = label_map.get(dataset_label, 0)
            else:
                # Fallback: classificar com keywords
                label = self.classify_text(utterance)

            texts.append(utterance)
            labels.append(label)

            # Mostrar progresso
            if (i + 1) % 100 == 0:
                print(f"  Processados: {i + 1}/{len(data)}")

        self.texts = texts
        self.labels = labels

        # Estatísticas
        print(f"\n[3/3] Processamento concluido!")
        print(f"  Total processado: {len(texts)}")
        print(f"  Safe (0): {labels.count(0)}")
        print(f"  Warning (1): {labels.count(1)}")
        print(f"  Critical (2): {labels.count(2)}")

        return texts, labels

    def normalize_text(self, text: str) -> str:
        """Normaliza texto: lowercase e remove pontuação exceto apóstrofos"""
        text = text.lower()
        # Remove pontuação exceto apóstrofo (para contrações: don't, i'm)
        text = re.sub(r"[^\w\s']", ' ', text)
        # Colapsa espaços múltiplos
        text = re.sub(r'\s+', ' ', text).strip()
        return text

    def create_sequences(self, texts: List[str]) -> np.ndarray:
        """
        Converte textos em sequências de índices de palavras

        Args:
            texts: Lista de frases

        Returns:
            Sequências padronizadas (numpy array)
        """
        # Criar vocabulário simples (com normalização)
        word_counts = {}
        for text in texts:
            words = self.normalize_text(text).split()
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1

        # Top MAX_WORDS palavras
        sorted_words = sorted(word_counts.items(), key=lambda x: x[1], reverse=True)
        top_words = [word for word, _ in sorted_words[:MAX_WORDS - 1]]  # -1 para <UNK>

        # Criar word_index (1-indexed, 0 é padding)
        self.word_index = {word: idx + 1 for idx, word in enumerate(top_words)}
        self.word_index['<UNK>'] = len(self.word_index) + 1

        print(f"\nVocabulario criado: {len(self.word_index)} palavras")

        # Converter textos para sequências (com normalização)
        sequences = []
        for text in texts:
            words = self.normalize_text(text).split()
            seq = [self.word_index.get(word, self.word_index['<UNK>']) for word in words]
            sequences.append(seq)

        # Padronizar comprimento
        padded_sequences = np.zeros((len(sequences), MAX_SEQUENCE_LENGTH), dtype=np.int32)
        for i, seq in enumerate(sequences):
            length = min(len(seq), MAX_SEQUENCE_LENGTH)
            padded_sequences[i, :length] = seq[:length]

        return padded_sequences

    def save_processed_data(self, X: np.ndarray, y: np.ndarray, split_name: str = "full"):
        """Salva dados processados"""
        save_path = PROCESSED_DATA_DIR / f"{split_name}_data.npz"
        np.savez(save_path, X=X, y=y)
        print(f"\nDados salvos em: {save_path}")

        # Salvar word_index
        word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"
        with open(word_index_path, 'wb') as f:
            pickle.dump(self.word_index, f)
        print(f"Vocabulario salvo em: {word_index_path}")

    def load_word_index(self) -> Dict[str, int]:
        """Carrega word_index salvo"""
        word_index_path = PROCESSED_DATA_DIR / "word_index.pkl"
        with open(word_index_path, 'rb') as f:
            self.word_index = pickle.load(f)
        return self.word_index


def main():
    """Script principal de processamento"""
    print("="*70)
    print("   PROCESSAMENTO DE DATASET - CLASSIFICACAO")
    print("="*70)

    processor = DataProcessor()

    # Carregar e processar
    texts, labels = processor.load_and_process_dataset()

    # Criar sequências
    print("\n[4/5] Criando sequencias de palavras...")
    X = processor.create_sequences(texts)
    y = np.array(labels)

    # Salvar
    print("\n[5/5] Salvando dados processados...")
    processor.save_processed_data(X, y)

    print("\n" + "="*70)
    print("   PROCESSAMENTO CONCLUIDO!")
    print("="*70)
    print(f"\nShape dos dados:")
    print(f"  X: {X.shape}")
    print(f"  y: {y.shape}")


if __name__ == "__main__":
    main()
