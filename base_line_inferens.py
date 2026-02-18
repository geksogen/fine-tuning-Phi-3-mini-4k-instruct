import os
os.environ["WANDB_DISABLED"] = "true"  # Disable tracking (no account needed)

import torch
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer
import time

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


# Test prompts for RAG evaluation
test_prompts = [
    {
        "context": "The Eiffel Tower was built between 1887-1889 for the 1889 World's Fair in Paris, France. It stands 330 meters tall.",
        "question": "When was the Eiffel Tower built?"
    },
    {
        "context": "Photosynthesis is the process by which plants use sunlight to synthesize nutrients from CO2 and water, producing oxygen.",
        "question": "What does photosynthesis produce?"
    },
    {
        "context": "Machine learning is a subset of AI that enables systems to learn from experience without being explicitly programmed.",
        "question": "What is machine learning?"
    }
]

baseline_results = []

def format_prompt(context, question):
    """Format context + question for RAG"""
    return f"""Context: {context}

Question: {question}
Answer:"""

# Enable inference mode (disables dropout, uses eval mode)
FastLanguageModel.for_inference(model)

print("="*80)
print("🔍 BASELINE MODEL PERFORMANCE")
print("="*80)

for i, p in enumerate(test_prompts, 1):
    print(f"\nTest {i}: {p['question']}")
    
    # Format prompt
    prompt = format_prompt(p['context'], p['question'])
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    
    # Generate answer
    start_time = time.time()
    outputs = model.generate(
        **inputs, 
        max_new_tokens=128,
        temperature=0.7,  # Some randomness for natural responses
        use_cache=True
    )
    gen_time = time.time() - start_time
    
    # Decode and extract answer
    response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    answer = response.split("Answer:")[-1].strip()
    
    print(f"Answer: {answer[:200]}...")
    print(f"Time: {gen_time:.2f}s")
    print("-"*80)
    
    # Store for comparison
    baseline_results.append({
        "question": p['question'],
        "answer": answer,
        "time": gen_time
    })

print("\n✅ Baseline complete")
