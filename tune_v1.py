import os
os.environ["WANDB_DISABLED"] = "true"  # Disable tracking (no account needed)
from comet_ml import Experiment
import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
import time
from transformers import TrainingArguments

experiment = Experiment(
            api_key="UrbE0ivoTXDslXhigdMis4rt7",
            project_name="Phi-3 Fine-tuning на SQuAD v2 для RTX4090"
        )

print(f"✅ Setup complete")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

MODEL_NAME = "unsloth/Phi-3-mini-4k-instruct"  # Pre-quantized version
MAX_SEQ_LENGTH = 2048  # Optimal for RAG (most contexts fit)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,  # Auto-detects best precision (fp16 or bf16)
    load_in_4bit=True,  # Enables 4-bit quantization (2GB instead of 8GB!)
)
print(f"✅ Model loaded")
print(f"Memory footprint: {model.get_memory_footprint() / 1e9:.2f} GB")


print("📥 Loading SQuAD v2 dataset...")
dataset = load_dataset("squad_v2", split="train")
print(f"✅ Loaded: {len(dataset):,} examples")

# Filter out unanswerable questions (SQuAD v2 includes these for training)
dataset = dataset.filter(lambda x: len(x['answers']['text']) > 0)
print(f"Filtered to: {len(dataset):,} answerable questions")

# Professional dataset size for finetuning
TRAIN_SIZE = 50000  # Sweet spot: quality results in reasonable time
VAL_SIZE = 5000     # 10% validation set

# Shuffle and select
dataset = dataset.shuffle(seed=42).select(range(TRAIN_SIZE + VAL_SIZE))
train_dataset = dataset.select(range(TRAIN_SIZE))
eval_dataset = dataset.select(range(TRAIN_SIZE, TRAIN_SIZE + VAL_SIZE))

print(f"\n📊 Dataset split:")
print(f"   Training: {len(train_dataset):,} examples")
print(f"   Validation: {len(eval_dataset):,} examples")

def format_training_data(examples):
    """Convert SQuAD format to instruction format"""
    texts = []
    
    for ctx, q, ans in zip(
        examples['context'], 
        examples['question'], 
        examples['answers']
    ):
        # Extract first answer (SQuAD has multiple for same question)
        answer_text = ans['text'][0] if ans['text'] else ""
        
        # Create instruction-following format
        text = f"""Context: {ctx}

Question: {q}

Answer: {answer_text}"""
        
        texts.append(text)
    
    return {"text": texts}

# Apply formatting
train_formatted = train_dataset.map(
    format_training_data,
    batched=True,
    remove_columns=train_dataset.column_names  # Remove original columns
)

print("✅ Data formatted for training")
print(f"\nSample formatted entry:")
print(train_formatted[0]['text'][:300] + "...")


# Форматируем ВАЛИДАЦИОННЫЙ датасет тоже
eval_formatted = eval_dataset.map(
    format_training_data,
    batched=True,
    remove_columns=eval_dataset.column_names
)
print(f"✅ Eval dataset formatted: {len(eval_formatted):,} examples")



model = FastLanguageModel.get_peft_model(
    model,
    r=16,  # LoRA rank: higher = more expressive, but slower
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",  # Attention layers
        "gate_proj", "up_proj", "down_proj"      # MLP layers
    ],
    lora_alpha=16,  # LoRA scaling factor
    lora_dropout=0.05,  # Regularization to prevent overfitting
    bias="none",  # Don't train bias terms
    use_gradient_checkpointing="unsloth",  # Save memory
)

# Calculate trainable parameters
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
total_params = sum(p.numel() for p in model.parameters())

print(f"✅ LoRA adapters applied")
print(f"\nTrainable parameters: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

training_args = TrainingArguments(
    output_dir="./phi3-rag-finetuned",
    
    # === Duration ===
    num_train_epochs=3,  # Industry standard for instruction tuning
    
    # === Batch Size ===
    per_device_train_batch_size=8,
    gradient_accumulation_steps=4,  # Effective batch size = 2 × 4 = 8
    
    # === Learning Rate ===
    learning_rate=2e-4,  # Standard for LoRA (higher than full finetuning)
    lr_scheduler_type="cosine",  # Smooth decay (better than linear)
    warmup_ratio=0.1,  # 10% warmup prevents early instability
    
    # === Optimizer ===
    optim="adamw_8bit",  # Memory-efficient AdamW
    weight_decay=0.01,  # L2 regularization
    
    # === Precision ===
    fp16=False,
    bf16=True,
    
    # === Logging & Checkpoints ===
    logging_steps=50,
    save_strategy="steps",
    save_steps=300,  # Save every 500 steps (can resume if disconnected!)
    save_total_limit=2,
    report_to="comet_ml",  # Keep only 2 checkpoints (save space)
    
    # === Validation ===
    eval_strategy="steps",
    eval_steps=200,

    # === Performance ===
    group_by_length=True,  # Group similar lengths (faster batching)
    seed=42,
)

print("✅ Training configuration set")
print(f"\nKey parameters:")
print(f"  Epochs: {training_args.num_train_epochs}")
print(f"  Effective batch size: {training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps}")
print(f"  Learning rate: {training_args.learning_rate}")
print(f"  Total steps: {(len(train_formatted) // (training_args.per_device_train_batch_size * training_args.gradient_accumulation_steps)) * training_args.num_train_epochs}")

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=train_formatted,
    eval_dataset=eval_formatted,
    dataset_text_field="text",  # Column with formatted text
    max_seq_length=MAX_SEQ_LENGTH,
    args=training_args,
)

print("✅ Trainer initialized")
print(f"Ready to train on {len(train_formatted):,} examples")

print("="*80)
print("🚀 STARTING TRAINING")
print("="*80)
print(f"Estimated time: 50-60 minutes on T4 GPU\n")

train_start = time.time()

# Train!
trainer_stats = trainer.train()

train_time = time.time() - train_start

# Save rezult
trainer.save_model(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)

print("\n" + "="*80)
print("✅ TRAINING COMPLETE")
print("="*80)
print(f"Total time: {train_time/60:.2f} minutes")
print(f"Final loss: {trainer_stats.training_loss:.4f}")

experiment.end()
