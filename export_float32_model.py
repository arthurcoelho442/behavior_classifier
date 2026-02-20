"""
Script para exportar modelo FLOAT32 (sem quantização INT8) para ESP32
"""
import sys
from pathlib import Path
import numpy as np

# Adiciona src ao path
sys.path.insert(0, str(Path(__file__).parent))

from src.models import BehaviorClassifier
from src.config import OUTPUTS_DIR, PROCESSED_DATA_DIR

def export_float32_to_header():
    """Exporta modelo FLOAT32 para header C"""
    print("="*70)
    print("   EXPORTACAO MODELO FLOAT32 PARA ESP32")
    print("="*70)

    # Verificar se modelo existe (tentar .keras e .h5)
    model_path_keras = OUTPUTS_DIR / "behavior_model.keras"
    model_path_h5 = OUTPUTS_DIR / "behavior_model.h5"

    # Escolher qual arquivo usar
    if model_path_h5.exists():
        model_path = model_path_h5
        print(f"\n[1/3] Carregando modelo HDF5...")
    elif model_path_keras.exists():
        model_path = model_path_keras
        print(f"\n[1/3] Carregando modelo Keras...")
    else:
        print(f"\nERRO: Modelo nao encontrado")
        print("Execute primeiro: python main.py train")
        return

    print(f"   Caminho: {model_path}")

    # Carregar modelo
    import tensorflow as tf

    try:
        model = tf.keras.models.load_model(
            str(model_path),
            compile=False
        )
        print(f"   Modelo carregado com sucesso!")

        # Criar classifier e atribuir o modelo
        classifier = BehaviorClassifier()
        classifier.model = model
    except Exception as e:
        print(f"\nERRO ao carregar modelo: {e}")
        print("\nTentando re-treinar modelo...")
        print("Execute: python main.py train")
        return

    # Converter para TFLite FLOAT32 (SEM quantização)
    print(f"\n[2/3] Convertendo para TFLite FLOAT32...")
    import tensorflow as tf

    converter = tf.lite.TFLiteConverter.from_keras_model(classifier.model)
    # NÃO usar quantização
    converter.optimizations = []  # Sem otimizações

    tflite_model = converter.convert()

    # Salvar .tflite
    tflite_path = OUTPUTS_DIR / "behavior_model_float32.tflite"
    with open(tflite_path, 'wb') as f:
        f.write(tflite_model)

    print(f"   Modelo FLOAT32 salvo: {tflite_path}")
    print(f"   Tamanho: {len(tflite_model)} bytes ({len(tflite_model)/1024:.1f} KB)")

    # Converter para header C
    print(f"\n[3/3] Convertendo para header C (model_data.h)...")

    output_path = Path("behavior_classifier") / "model_data.h"

    with open(output_path, 'w') as f:
        f.write("// ARQUIVO GERADO AUTOMATICAMENTE\n")
        f.write("// Modelo TFLite FLOAT32 (sem quantizacao INT8)\n")
        f.write(f"// Tamanho: {len(tflite_model)} bytes\n\n")
        f.write("#ifndef MODEL_DATA_H\n")
        f.write("#define MODEL_DATA_H\n\n")

        # Alinhamento para performance
        f.write("alignas(8) const unsigned char g_model[] = {\n")

        # Escrever bytes em hex
        for i, byte in enumerate(tflite_model):
            f.write(f"0x{byte:02x}, ")
            if (i + 1) % 12 == 0:
                f.write("\n")

        f.write("\n};\n\n")
        f.write(f"const unsigned int g_model_len = {len(tflite_model)};\n\n")
        f.write("#endif // MODEL_DATA_H\n")

    print(f"   Header salvo: {output_path}")

    print("\n" + "="*70)
    print("   EXPORTACAO CONCLUIDA!")
    print("="*70)
    print(f"\nArquivo para ESP32: {output_path}")
    print(f"Tamanho: {len(tflite_model)/1024:.1f} KB")
    print("\nProximo passo:")
    print("  1. Compile behavior_classifier.ino no Arduino IDE")
    print("  2. Faca upload para ESP32")
    print("  3. Teste no Serial Monitor")

if __name__ == "__main__":
    export_float32_to_header()
