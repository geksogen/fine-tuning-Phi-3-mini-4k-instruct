import os
os.environ["WANDB_DISABLED"] = "true"

import torch
from unsloth import FastLanguageModel
from peft import PeftModel
import time

print(f"✅ Setup complete")
print(f"PyTorch: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# ============================================================
# CONFIGURATION
# ============================================================
BASE_MODEL_NAME = "unsloth/Phi-3-mini-4k-instruct"
FINETUNED_ADAPTER_PATH = "./phi3-rag-finetuned/checkpoint-4689"
MAX_SEQ_LENGTH = 2048

# ============================================================
# TEST PROMPTS
# ============================================================
test_prompts = [
    {
        "context": "The Eiffel Tower was built between 1887-1889 for the "
                   "1889 World's Fair in Paris, France. It stands 330 meters tall.",
        "question": "When was the Eiffel Tower built?"
    },
    {
        "context": "Photosynthesis is the process by which plants use sunlight "
                   "to synthesize nutrients from CO2 and water, producing oxygen.",
        "question": "What does photosynthesis produce?"
    },
    {
        "context": "Machine learning is a subset of AI that enables systems to "
                   "learn from experience without being explicitly programmed.",
        "question": "What is machine learning?"
    }
]


def format_prompt(context, question):
    return f"""Context: {context}

Question: {question}
Answer:"""


def run_inference(model, tokenizer, test_prompts, model_label="MODEL"):
    FastLanguageModel.for_inference(model)
    results = []

    print("=" * 80)
    print(f"🔍 {model_label} PERFORMANCE")
    print("=" * 80)

    for i, p in enumerate(test_prompts, 1):
        print(f"\n  Test {i}: {p['question']}")

        prompt = format_prompt(p['context'], p['question'])
        inputs = tokenizer([prompt], return_tensors="pt").to("cuda")

        start_time = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            temperature=0.7,
            use_cache=True
        )
        gen_time = time.time() - start_time

        response = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
        answer = response.split("Answer:")[-1].strip()

        print(f"  Answer: {answer[:200]}")
        print(f"  Time:   {gen_time:.2f}s")
        print("-" * 80)

        results.append({
            "question": p['question'],
            "answer": answer,
            "time": gen_time
        })

    return results


# ============================================================
# 1. BASELINE MODEL
# ============================================================
print("\n📦 Loading BASELINE model...")
base_model, base_tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)
print(f"✅ Baseline model loaded")
print(f"   Memory footprint: {base_model.get_memory_footprint() / 1e9:.2f} GB")

baseline_results = run_inference(
    base_model, base_tokenizer, test_prompts,
    model_label="BASELINE MODEL"
)
print("\n✅ Baseline evaluation complete")

del base_model
del base_tokenizer
torch.cuda.empty_cache()
print("🗑️  Baseline model unloaded, GPU memory freed\n")

# ============================================================
# 2. FINE-TUNED MODEL (base + LoRA adapters)
# ============================================================
print("📦 Loading FINE-TUNED model...")
print(f"   Base model:    {BASE_MODEL_NAME}")
print(f"   LoRA adapters: {FINETUNED_ADAPTER_PATH}")

if not os.path.isdir(FINETUNED_ADAPTER_PATH):
    raise FileNotFoundError(
        f"❌ Adapter directory not found: {FINETUNED_ADAPTER_PATH}"
    )

# Check what files exist
adapter_files = os.listdir(FINETUNED_ADAPTER_PATH)
print(f"   Files found: {adapter_files}")

# Step 2a: Load the BASE model again
ft_model, ft_tokenizer = FastLanguageModel.from_pretrained(
    model_name=BASE_MODEL_NAME,
    max_seq_length=MAX_SEQ_LENGTH,
    dtype=None,
    load_in_4bit=True,
)

# Step 2b: Apply LoRA adapters on top
ft_model = PeftModel.from_pretrained(
    ft_model,
    FINETUNED_ADAPTER_PATH,
)

print(f"✅ Fine-tuned model loaded (base + LoRA)")
print(f"   Memory footprint: {ft_model.get_memory_footprint() / 1e9:.2f} GB")

finetuned_results = run_inference(
    ft_model, ft_tokenizer, test_prompts,
    model_label="FINE-TUNED MODEL"
)
print("\n✅ Fine-tuned evaluation complete")

# ============================================================
# 3. SIDE-BY-SIDE COMPARISON
# ============================================================
print("\n")
print("=" * 80)
print("📊 SIDE-BY-SIDE COMPARISON: BASELINE vs FINE-TUNED")
print("=" * 80)

total_baseline_time = 0.0
total_finetuned_time = 0.0

for i, (b, f) in enumerate(zip(baseline_results, finetuned_results), 1):
    print(f"\n{'─' * 80}")
    print(f"  Question {i}: {b['question']}")
    print(f"{'─' * 80}")
    print(f"  🔵 BASELINE    ({b['time']:.2f}s): {b['answer'][:300]}")
    print(f"  🟢 FINE-TUNED  ({f['time']:.2f}s): {f['answer'][:300]}")

    total_baseline_time += b['time']
    total_finetuned_time += f['time']

print(f"\n{'=' * 80}")
print(f"📈 SUMMARY")
print(f"{'=' * 80}")
print(f"  Total time (baseline):   {total_baseline_time:.2f}s")
print(f"  Total time (fine-tuned): {total_finetuned_time:.2f}s")

if total_finetuned_time > 0:
    speedup = total_baseline_time / total_finetuned_time
    if speedup > 1:
        print(f"  ⚡ Fine-tuned is {speedup:.2f}x faster")
    else:
        print(f"  🐢 Fine-tuned is {1/speedup:.2f}x slower")

avg_bl = sum(len(b['answer']) for b in baseline_results) / len(baseline_results)
avg_ft = sum(len(f['answer']) for f in finetuned_results) / len(finetuned_results)
print(f"  Avg answer length (baseline):   {avg_bl:.0f} chars")
print(f"  Avg answer length (fine-tuned): {avg_ft:.0f} chars")

# ============================================================
# 4. SAVE RESULTS
# ============================================================
import json

output = {
    "baseline": baseline_results,
    "finetuned": finetuned_results,
    "summary": {
        "baseline_time": round(total_baseline_time, 3),
        "finetuned_time": round(total_finetuned_time, 3),
    }
}

with open("./evaluation_results.json", "w", encoding="utf-8") as fp:
    json.dump(output, fp, indent=2, ensure_ascii=False)
print(f"\n💾 Results saved to ./evaluation_results.json")
print(f"✅ All done!")