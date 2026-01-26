"""
Modelo de classificação de comportamentos perigosos
Otimizado para ESP32 (pequeno e leve)
"""
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from pathlib import Path
from typing import Optional, Tuple
import pickle

from src.config import (
    MAX_WORDS, MAX_SEQUENCE_LENGTH, EMBEDDING_DIM,
    NUM_CLASSES, CLASS_NAMES,
    BATCH_SIZE, EPOCHS, VALIDATION_SPLIT, LEARNING_RATE,
    OUTPUTS_DIR, TFLITE_MODEL_PATH, TFLITE_QUANTIZED_PATH
)


class BehaviorClassifier:
    """
    Classificador de comportamentos perigosos
    Arquitetura: Embedding -> LSTM -> Dense
    """

    def __init__(self, vocab_size: int = MAX_WORDS + 1):
        """
        Args:
            vocab_size: Tamanho do vocabulário (+1 para padding)
        """
        self.vocab_size = vocab_size
        self.model = None
        self.word_index = None

    def build_model(self, model_type: str = "lstm") -> keras.Model:
        """
        Constrói modelo de classificação

        Args:
            model_type: Tipo do modelo ('lstm', 'gru', 'simple')

        Returns:
            Modelo Keras compilado
        """
        print(f"\n[BUILD] Criando modelo tipo: {model_type}")

        if model_type == "lstm":
            model = self._build_lstm_model()
        elif model_type == "gru":
            model = self._build_gru_model()
        elif model_type == "simple":
            model = self._build_simple_model()
        else:
            raise ValueError(f"Tipo de modelo desconhecido: {model_type}")

        # Compilar
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=LEARNING_RATE),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )

        self.model = model

        # Construir modelo (necessário para count_params funcionar)
        model.build(input_shape=(None, MAX_SEQUENCE_LENGTH))

        # Resumo
        print(f"\n[RESUMO] Arquitetura do modelo:")
        model.summary()

        # Contar parâmetros
        total_params = model.count_params()
        print(f"\n[INFO] Total de parametros: {total_params:,}")
        print(f"[INFO] Tamanho estimado: ~{total_params * 4 / 1024 / 1024:.2f} MB (float32)")

        return model

    def _build_lstm_model(self) -> keras.Model:
        """Modelo com LSTM (melhor precisão, mais pesado)"""
        model = keras.Sequential([
            # Embedding layer
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=EMBEDDING_DIM,
                input_length=MAX_SEQUENCE_LENGTH,
                name='embedding'
            ),

            # LSTM layer (pequeno)
            layers.LSTM(64, name='lstm'),

            # Dropout para regularização
            layers.Dropout(0.5, name='dropout'),

            # Output layer
            layers.Dense(NUM_CLASSES, activation='softmax', name='output')
        ], name='BehaviorLSTM')

        return model

    def _build_gru_model(self) -> keras.Model:
        """Modelo com GRU (menor que LSTM, boa precisão)"""
        model = keras.Sequential([
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=EMBEDDING_DIM,
                input_length=MAX_SEQUENCE_LENGTH,
                name='embedding'
            ),
            layers.GRU(48, name='gru'),
            layers.Dropout(0.4, name='dropout'),
            layers.Dense(NUM_CLASSES, activation='softmax', name='output')
        ], name='BehaviorGRU')

        return model

    def _build_simple_model(self) -> keras.Model:
        """Modelo simples (GlobalMaxPooling + Dense) - MAIS LEVE"""
        model = keras.Sequential([
            layers.Embedding(
                input_dim=self.vocab_size,
                output_dim=EMBEDDING_DIM,
                input_length=MAX_SEQUENCE_LENGTH,
                name='embedding'
            ),
            layers.GlobalMaxPooling1D(name='pooling'),

            # Primeira camada densa
            layers.Dense(32, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.01),
                        name='dense1'),
            layers.Dropout(0.5, name='dropout1'),  # Aumentado de 0.3 para 0.5

            # Segunda camada densa (adicional)
            layers.Dense(16, activation='relu',
                        kernel_regularizer=keras.regularizers.l2(0.01),
                        name='dense2'),
            layers.Dropout(0.3, name='dropout2'),

            layers.Dense(NUM_CLASSES, activation='softmax', name='output')
        ], name='BehaviorSimple')

        return model

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        epochs: int = EPOCHS,
        batch_size: int = BATCH_SIZE,
        validation_split: float = VALIDATION_SPLIT
    ) -> keras.callbacks.History:
        """
        Treina o modelo

        Args:
            X_train: Sequências de entrada (shape: [num_samples, seq_length])
            y_train: Labels (shape: [num_samples])
            epochs: Número de épocas
            batch_size: Tamanho do batch
            validation_split: Porcentagem para validação

        Returns:
            Histórico de treinamento
        """
        if self.model is None:
            raise ValueError("Modelo não foi criado. Execute build_model() primeiro.")

        print("\n" + "="*70)
        print("   TREINAMENTO")
        print("="*70)
        print(f"  Epocas: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Validacao: {validation_split * 100}%")
        print(f"  Dados: {X_train.shape[0]} exemplos")

        # Calcular class weights para balancear classes
        from sklearn.utils.class_weight import compute_class_weight
        unique_classes = np.unique(y_train)
        class_weights = compute_class_weight(
            'balanced',
            classes=unique_classes,
            y=y_train
        )
        class_weight_dict = dict(zip(unique_classes, class_weights))

        print(f"\n  Class weights (balanceamento):")
        class_names = ["safe", "warning", "critical"]
        for cls_idx, weight in class_weight_dict.items():
            print(f"    {class_names[cls_idx]:8s}: {weight:.2f}")
        print()

        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                verbose=1
            )
        ]

        # Treinar com class weights
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            class_weight=class_weight_dict,  # Balanceamento de classes
            callbacks=callbacks,
            verbose=1
        )

        return history

    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Tuple[float, float]:
        """Avalia modelo"""
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=0)
        print(f"\n[EVAL] Loss: {loss:.4f} | Accuracy: {accuracy*100:.2f}%")
        return loss, accuracy

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predição de classes"""
        predictions = self.model.predict(X, verbose=0)
        return np.argmax(predictions, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predição de probabilidades"""
        return self.model.predict(X, verbose=0)

    def save_model(self, path: Optional[Path] = None):
        """Salva modelo em formato Keras"""
        if path is None:
            path = OUTPUTS_DIR / "behavior_model.keras"

        self.model.save(path)
        print(f"\n[SAVE] Modelo salvo em: {path}")

    def load_model(self, path: Optional[Path] = None):
        """Carrega modelo Keras"""
        if path is None:
            path = OUTPUTS_DIR / "behavior_model.keras"

        self.model = keras.models.load_model(path)
        print(f"\n[LOAD] Modelo carregado de: {path}")

    def convert_to_tflite(
        self,
        quantize: bool = False,
        output_path: Optional[Path] = None,
        representative_data: Optional[np.ndarray] = None
    ) -> bytes:
        """
        Converte modelo para TensorFlow Lite

        Args:
            quantize: Se True, aplica quantização INT8
            output_path: Caminho para salvar .tflite
            representative_data: Dados para calibração (necessário para INT8)

        Returns:
            Modelo TFLite em bytes
        """
        if self.model is None:
            raise ValueError("Modelo não foi criado.")

        print("\n" + "="*70)
        print("   CONVERSAO PARA TENSORFLOW LITE")
        print("="*70)

        # Converter
        converter = tf.lite.TFLiteConverter.from_keras_model(self.model)

        if quantize:
            print("\n[QUANTIZE] Aplicando quantizacao INT8...")
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            # Representative dataset para calibração
            if representative_data is not None:
                def representative_dataset():
                    for i in range(min(100, len(representative_data))):
                        yield [representative_data[i:i+1].astype(np.float32)]

                converter.representative_dataset = representative_dataset

                # Full integer quantization
                converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
                converter.inference_input_type = tf.int8
                converter.inference_output_type = tf.int8
            else:
                # Dynamic range quantization (não precisa de representative dataset)
                print("[INFO] Usando dynamic range quantization (sem representative dataset)")

        tflite_model = converter.convert()

        # Salvar
        if output_path is None:
            output_path = TFLITE_QUANTIZED_PATH if quantize else TFLITE_MODEL_PATH

        with open(output_path, 'wb') as f:
            f.write(tflite_model)

        # Informações
        size_kb = len(tflite_model) / 1024
        print(f"\n[SAVE] Modelo TFLite salvo em: {output_path}")
        print(f"[INFO] Tamanho: {size_kb:.2f} KB")

        if quantize:
            print(f"[INFO] Quantizado: INT8")
        else:
            print(f"[INFO] Formato: FLOAT32")

        return tflite_model

    def load_word_index(self, word_index_path: Path):
        """Carrega vocabulário"""
        with open(word_index_path, 'rb') as f:
            self.word_index = pickle.load(f)
        print(f"\n[LOAD] Vocabulario carregado: {len(self.word_index)} palavras")

    def text_to_sequence(self, text: str) -> np.ndarray:
        """Converte texto para sequência (para inferência)"""
        if self.word_index is None:
            raise ValueError("word_index não carregado. Use load_word_index() primeiro.")

        words = text.lower().split()
        seq = [self.word_index.get(word, self.word_index.get('<UNK>', 0)) for word in words]

        # Padronizar
        padded = np.zeros((1, MAX_SEQUENCE_LENGTH), dtype=np.int32)
        length = min(len(seq), MAX_SEQUENCE_LENGTH)
        padded[0, :length] = seq[:length]

        return padded

    def predict_text(self, text: str) -> Tuple[str, np.ndarray]:
        """
        Prediz classe de um texto

        Returns:
            classe: Nome da classe ('safe', 'warning', 'critical')
            probas: Probabilidades de cada classe
        """
        seq = self.text_to_sequence(text)
        probas = self.predict_proba(seq)[0]
        class_idx = np.argmax(probas)
        class_name = CLASS_NAMES[class_idx]

        return class_name, probas
