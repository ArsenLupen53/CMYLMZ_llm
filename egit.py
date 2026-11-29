# egit.py
import torch
from datasets import load_dataset
from transformers import (AutoTokenizer, AutoModelForCausalLM,
                          DataCollatorForLanguageModeling, Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

MODEL = "Qwen/Qwen2.5-1.5B"
CUDA = torch.cuda.is_available()

tok = AutoTokenizer.from_pretrained(MODEL)
tok.pad_token = tok.pad_token or tok.eos_token

if CUDA:
    # NVIDIA GPU: 4-bit QLoRA
    from transformers import BitsAndBytesConfig
    from peft import prepare_model_for_kbit_training
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(MODEL, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
else:
    # Mac (MPS) / CPU: bitsandbytes 4-bit ve fp16 karışık hassasiyet burada çalışmaz,
    # model float32 yüklenir, LoRA yine sadece küçük adaptörü eğitir.
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
model.config.use_cache = False

model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"]))
model.print_trainable_parameters()

ds = load_dataset("json", data_files={"train": "train.jsonl", "val": "val.jsonl"})
ds = ds.map(lambda b: tok(b["text"], truncation=True, max_length=512),
            batched=True, remove_columns=["text"])

args = TrainingArguments(
    output_dir="out", num_train_epochs=3,
    per_device_train_batch_size=4 if CUDA else 1,
    gradient_accumulation_steps=4 if CUDA else 16,   # efektif batch = 16
    learning_rate=2e-4, warmup_steps=0.05,          # <1 ise oran olarak yorumlanır
    lr_scheduler_type="cosine", fp16=CUDA, logging_steps=1,
    eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
    report_to="none")

Trainer(model=model, args=args, train_dataset=ds["train"], eval_dataset=ds["val"],
        data_collator=DataCollatorForLanguageModeling(tok, mlm=False)).train()

model.save_pretrained("lora-out")
tok.save_pretrained("lora-out")
