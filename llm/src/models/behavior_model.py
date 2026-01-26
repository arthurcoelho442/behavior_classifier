"""
Modelo para detecção de comportamentos perigosos em pacientes com demência
"""
from pathlib import Path
from typing import Optional, List
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

try:
    import torch
    import unsloth
    from unsloth import FastLanguageModel
    from trl import SFTTrainer
    from transformers import TrainingArguments, TrainerCallback
    from datasets import load_dataset
    UNSLOTH_AVAILABLE = True
except ImportError as e:
    logger.warning(f"Unsloth e/ou dependências não disponíveis: {e}")
    UNSLOTH_AVAILABLE = False
    torch = None


class BehaviorDetectionModel:
    """
    Modelo LLM para detecção de comportamentos perigosos
    """

    def __init__(
        self,
        model_name: str = "unsloth/llama-3-8b-bnb-4bit",
        max_seq_length: int = 2048,
        load_in_4bit: bool = True
    ):
        """
        Inicializa o modelo

        Args:
            model_name: Nome do modelo no HuggingFace
            max_seq_length: Tamanho máximo de sequência
            load_in_4bit: Se True, carrega em 4-bit
        """
        if not UNSLOTH_AVAILABLE:
            raise ImportError(
                "Unsloth não disponível. Instale com: "
                "pip install 'unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git'"
            )

        self.model_name = model_name
        self.max_seq_length = max_seq_length
        self.load_in_4bit = load_in_4bit
        self.model = None
        self.tokenizer = None

        logger.info(f"Inicializando BehaviorDetectionModel: {model_name}")

    def load_model(self):
        """Carrega o modelo base"""
        logger.info("Carregando modelo base...")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
        )
        logger.info("Modelo carregado com sucesso")

    def apply_lora(
        self,
        r: int = 16,
        lora_alpha: int = 16,
        lora_dropout: float = 0,
        target_modules: Optional[List[str]] = None
    ):
        """
        Aplica LoRA ao modelo

        Args:
            r: Rank do LoRA
            lora_alpha: Alpha do LoRA
            lora_dropout: Dropout do LoRA
            target_modules: Módulos alvo
        """
        if target_modules is None:
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]

        logger.info(f"Aplicando LoRA (r={r}, alpha={lora_alpha})...")
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=r,
            target_modules=target_modules,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            bias="none",
            use_gradient_checkpointing=True,
            random_state=3407,
            max_seq_length=self.max_seq_length,
            use_rslora=False,
            loftq_config=None
        )
        logger.info("LoRA aplicado com sucesso")

    def load_dataset(self, data_path: Path):
        """
        Carrega dataset de treinamento

        Args:
            data_path: Caminho para o JSON

        Returns:
            Dataset carregado
        """
        logger.info(f"Carregando dataset: {data_path}")
        dataset = load_dataset("json", data_files={"train": str(data_path)}, split="train")
        logger.info(f"Dataset carregado: {len(dataset)} exemplos")
        return dataset

    def train(
        self,
        train_dataset,
        output_dir: Path,
        batch_size: int = 2,
        gradient_accumulation_steps: int = 4,
        warmup_steps: int = 10,
        max_steps: int = 60,
        learning_rate: float = 2e-4,
        weight_decay: float = 0.01,
        logging_steps: int = 1,
        callbacks: Optional[List[TrainerCallback]] = None
    ):
        """
        Treina o modelo

        Args:
            train_dataset: Dataset de treinamento
            output_dir: Diretório de saída
            batch_size: Tamanho do batch
            gradient_accumulation_steps: Steps de acumulação
            warmup_steps: Steps de warmup
            max_steps: Máximo de steps
            learning_rate: Taxa de aprendizado
            weight_decay: Weight decay
            logging_steps: Intervalo de logging
            callbacks: Callbacks customizados

        Returns:
            Trainer
        """
        import os
        os.environ["WANDB_DISABLED"] = "true"

        logger.info("Iniciando treinamento...")

        trainer = SFTTrainer(
            model=self.model,
            train_dataset=train_dataset,
            dataset_text_field="text",
            max_seq_length=self.max_seq_length,
            tokenizer=self.tokenizer,
            args=TrainingArguments(
                per_device_train_batch_size=batch_size,
                gradient_accumulation_steps=gradient_accumulation_steps,
                warmup_steps=warmup_steps,
                max_steps=max_steps,
                fp16=not torch.cuda.is_bf16_supported(),
                bf16=torch.cuda.is_bf16_supported(),
                logging_steps=logging_steps,
                output_dir=str(output_dir),
                optim="adamw_8bit",
                weight_decay=weight_decay,
                lr_scheduler_type="linear",
                seed=3407,
                report_to="none",
            ),
            callbacks=callbacks or []
        )

        trainer.train()
        logger.info("Treinamento concluído")

        return trainer

    def generate_text(self, prompt: str, max_new_tokens: int = 30) -> str:
        """
        Gera texto a partir de um prompt

        Args:
            prompt: Texto de entrada
            max_new_tokens: Número máximo de tokens

        Returns:
            Texto gerado
        """
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(device)
        outputs = self.model.generate(**inputs, max_new_tokens=max_new_tokens)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def save_model(self, save_path: Path):
        """
        Salva o modelo treinado

        Args:
            save_path: Caminho para salvar
        """
        self.model.save_pretrained(str(save_path))
        self.tokenizer.save_pretrained(str(save_path))
        logger.info(f"Modelo salvo em: {save_path}")

    def load_trained_model(self, model_path: Path):
        """
        Carrega um modelo já treinado

        Args:
            model_path: Caminho do modelo
        """
        logger.info(f"Carregando modelo treinado: {model_path}")
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(model_path),
            max_seq_length=self.max_seq_length,
            dtype=None,
            load_in_4bit=self.load_in_4bit,
        )
        logger.info("Modelo treinado carregado")
