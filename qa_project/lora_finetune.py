"""
LoRA 微调脚本 — 使用预训练对话模型微调心理咨询问答

用法：
  pip install transformers peft datasets accelerate
  python lora_finetune.py

需要 CUDA PyTorch (torch 2.x+cu1xx)
"""

import json
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForSeq2Seq,
)
from peft import LoraConfig, get_peft_model, TaskType
from datasets import Dataset

# ---------- 配置 ----------
BASE_MODEL = "Qwen/Qwen2.5-1.5B"  # 可换 "THUDM/chatglm3-6b", "gpt2"
DATA_PATH = "./data/PsyDTCorpus.json"
OUTPUT_DIR = "./model_output/lora_qwen"
LORA_R = 8
LORA_ALPHA = 32
LORA_DROPOUT = 0.1
MAX_LENGTH = 256
BATCH_SIZE = 8
GRADIENT_ACCUMULATION = 4  # 等效 batch_size = 32
EPOCHS = 5
LR = 2e-4

# ---------- 数据准备 ----------
def build_instruction(question, answer):
    return {
        "input": f"以下是一个心理咨询对话，请根据用户的问题给出专业的回答。\n用户：{question}\n助手：",
        "output": answer
    }


def load_data(path):
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    samples = []
    for dialogue in raw:
        msgs = dialogue["messages"]
        for i in range(len(msgs) - 1):
            if msgs[i]["role"] == "user" and msgs[i + 1]["role"] == "assistant":
                samples.append(build_instruction(
                    msgs[i]["content"],
                    msgs[i + 1]["content"]
                ))
    return samples


def tokenize_fn(example, tokenizer):
    model_inputs = tokenizer(
        example["input"],
        max_length=MAX_LENGTH,
        truncation=True,
        padding=False,
    )
    labels = tokenizer(
        example["output"],
        max_length=MAX_LENGTH,
        truncation=True,
        padding=False,
    )
    model_inputs["labels"] = labels["input_ids"]
    return model_inputs


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL,
        trust_remote_code=True,
        padding_side="right",
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        device_map="auto",
    )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=LORA_R,
        lora_alpha=LORA_ALPHA,
        lora_dropout=LORA_DROPOUT,
        target_modules=["q_proj", "v_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    raw_data = load_data(DATA_PATH)
    dataset = Dataset.from_list(raw_data)
    dataset = dataset.map(lambda x: tokenize_fn(x, tokenizer), remove_columns=dataset.column_names)

    split = dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split["train"]
    eval_dataset = split["test"]

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION,
        num_train_epochs=EPOCHS,
        logging_steps=50,
        save_strategy="epoch",
        evaluation_strategy="epoch",
        learning_rate=LR,
        fp16=device.type == "cuda",
        report_to="none",
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForSeq2Seq(tokenizer, padding=True),
    )

    trainer.train()
    trainer.save_model(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"LoRA model saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
