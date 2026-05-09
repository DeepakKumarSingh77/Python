# =========================================
# QLORA TRAINING - SIMPLE WORKING CODE
# =========================================

# pip install transformers peft bitsandbytes accelerate datasets torch

import torch
from datasets import Dataset

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling
)

from peft import (
    LoraConfig,
    get_peft_model
)

# =========================================
# 1. LOAD MODEL (4-BIT)
# =========================================

model_name = "meta-llama/Llama-3.2-1B"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4"
)

tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    quantization_config=bnb_config,
    device_map="auto"
)

# =========================================
# 2. ADD LORA
# =========================================

lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    task_type="CAUSAL_LM"
)

model = get_peft_model(model, lora_config)

model.print_trainable_parameters()

# =========================================
# 3. CREATE SIMPLE DATASET
# =========================================

data = [
    {"text": "Question: What is RAG?\nAnswer: Retrieval-Augmented Generation combines search with LLM."},
    {"text": "Question: What is LoRA?\nAnswer: LoRA trains small adapter layers instead of full model."},
    {"text": "Question: What is QLoRA?\nAnswer: QLoRA uses quantization + LoRA for efficient training."}
]

dataset = Dataset.from_list(data)

# =========================================
# 4. TOKENIZE DATA
# =========================================

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

tokenized_dataset = dataset.map(tokenize)

# =========================================
# 5. TRAINING SETUP
# =========================================

training_args = TrainingArguments(
    output_dir="./qlora-output",
    per_device_train_batch_size=2,
    num_train_epochs=3,
    logging_steps=1,
    save_steps=10,
    learning_rate=2e-4,
    fp16=True
)

data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False
)

trainer = Trainer(
    model=model,
    train_dataset=tokenized_dataset,
    args=training_args,
    data_collator=data_collator
)

# =========================================
# 6. TRAIN (THIS WAS MISSING BEFORE)
# =========================================

trainer.train()

# =========================================
# 7. TEST AFTER TRAINING
# =========================================

prompt = "Question: What is QLoRA?\nAnswer:"

inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

outputs = model.generate(**inputs, max_new_tokens=50)

print("\n===== OUTPUT AFTER TRAINING =====\n")
print(tokenizer.decode(outputs[0], skip_special_tokens=True))