import os
# 使用国内镜像源加速
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
# 【关键隔离】：严格限制只允许看见并使用 0 号物理显卡
os.environ["CUDA_VISIBLE_DEVICES"] = "0" 

import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, TaskType
from tqdm import tqdm

# 在一切开始前，清空刚才 OOM 遗留的显存垃圾
torch.cuda.empty_cache()

# ==========================================
# 1. 打造大模型专属数据集
# ==========================================
class PotteryInstructionDataset(Dataset):
    def __init__(self, data_path, tokenizer, max_length=512):
        self.data = []
        with open(data_path, 'r', encoding='utf-8') as f:
            for line in f:
                self.data.append(json.loads(line.strip()))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_path = item['image']
        instruction = item['instruction']
        target = item['output']

        # 按照 Qwen-VL 的专用对话模板拼接字符串
        raw_text = f"<|im_start|>user\nPicture 1: <img>{img_path}</img>\n{instruction}<|im_end|>\n<|im_start|>assistant\n{target}<|im_end|>"
        
        tokens = self.tokenizer(
            raw_text, 
            truncation=True, 
            max_length=self.max_length, 
            padding='max_length', 
            return_tensors='pt'
        )
        
        input_ids = tokens['input_ids'].squeeze(0)
        attention_mask = tokens['attention_mask'].squeeze(0)
        
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

# ==========================================
# 2. 训练主循环 (含极致显存优化)
# ==========================================
def main():
    JSONL_PATH = 'pottery_instruction_data_linux.jsonl'
    
    # 🌟 显存优化黑科技配置
    BATCH_SIZE = 1           # 物理显存每次只吃 1 张图！
    ACCUMULATION_STEPS = 4   # 攒够 4 次误差再更新一次权重
    
    EPOCHS = 10
    LEARNING_RATE = 2e-5
    # 因为上面配置了 CUDA_VISIBLE_DEVICES="0"，这里的 cuda:0 就是绝对安全的
    DEVICE = "cuda:0"

    print("🚀 正在从本地缓存加载 Qwen-VL-Chat 7B 模型...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen-VL-Chat", trust_remote_code=True)
    tokenizer.pad_token_id = tokenizer.eod_id

    # 严格绑定设备映射到 0 号卡，并开启半精度
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen-VL-Chat", 
        device_map={"": 0}, 
        trust_remote_code=True, 
        bf16=True 
    ).eval()

    # 🌟 显存优化核心：开启梯度检查点，极大节省中间激活值的显存占用！
    model.gradient_checkpointing_enable()

    print("✨ 正在注入 LoRA 参数...")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["c_attn", "w1", "w2"]
    )
    model = get_peft_model(model, peft_config)
    
    # 因为开启了梯度检查点，必须让模型知道输入的嵌入层需要求导
    model.enable_input_require_grads()
    
    dataset = PotteryInstructionDataset(JSONL_PATH, tokenizer)
    # drop_last=True 能够防止最后剩下的不够一个批次的数据引起维度报错
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    
    print(f"\n🔥 开始 LoRA 微调！(物理 Batch Size={BATCH_SIZE}, 等效 Batch Size={BATCH_SIZE * ACCUMULATION_STEPS})\n")
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0
        optimizer.zero_grad() # 每一轮开始前先清空旧梯度
        
        train_loop = tqdm(dataloader, desc=f'Epoch [{epoch+1}/{EPOCHS}]')
        
        for step, batch in enumerate(train_loop):
            input_ids = batch['input_ids'].to(DEVICE)
            attention_mask = batch['attention_mask'].to(DEVICE)
            labels = batch['labels'].to(DEVICE)
            
            # 前向传播
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels
            )
            
            # 将 loss 除以累加步数，防止梯度爆炸
            loss = outputs.loss / ACCUMULATION_STEPS
            loss.backward()
            
            # 判断是否攒够了累加步数
            if (step + 1) % ACCUMULATION_STEPS == 0:
                optimizer.step()
                optimizer.zero_grad() # 更新完立刻清零，准备下一波
            
            # 记录真实量级的 loss 用于进度条展示
            actual_loss = loss.item() * ACCUMULATION_STEPS
            total_loss += actual_loss
            train_loop.set_postfix(loss=f"{actual_loss:.4f}")
            
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch+1} 结束 | 平均 Loss: {avg_loss:.4f}")

    save_dir = "pottery_qwen_lora_weights"
    print(f"\n🎉 训练圆满结束！正在将 LoRA 专家权重保存至: {save_dir}")
    model.save_pretrained(save_dir)

if __name__ == "__main__":
    main()