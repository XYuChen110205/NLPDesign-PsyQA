"""
LoRA 推理脚本 — 交互式心理咨询问答
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

LORA_PATH = "./model_output/lora_qwen"
BASE_MODEL = "Qwen/Qwen2.5-1.5B"


def load_lora_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16 if device.type == "cuda" else torch.float32,
        trust_remote_code=True,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, LORA_PATH)
    model.eval()
    return model, tokenizer, device


def generate_answer(model, tokenizer, question, device, max_new_tokens=120):
    prompt = f"以下是一个心理咨询对话，请根据用户的问题给出专业的回答。\n用户：{question}\n助手："
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()


def chat():
    model, tokenizer, device = load_lora_model()
    print(f"Device: {device}")
    print("输入问题（输入 q 退出）：")
    while True:
        text = input("\n>>> ")
        if text.strip().lower() == "q":
            break
        answer = generate_answer(model, tokenizer, text, device)
        print("AI:", answer)


if __name__ == "__main__":
    model, tokenizer, device = load_lora_model()
    test_questions = [
        "我感觉最近自己情绪特别不稳定",
        "我最近总是失眠，怎么办",
        "和同事相处不来，很烦恼",
    ]
    for q in test_questions:
        answer = generate_answer(model, tokenizer, q, device)
        print(f"Q: {q}")
        print(f"A: {answer}\n")
