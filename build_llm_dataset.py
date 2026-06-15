import json
import pandas as pd
from tqdm import tqdm

def build_instruction_dataset():
    # 1. 加载你原始的 JSON 列表
    JSON_PATH = 'pottery_dataset_index.json'
    with open(JSON_PATH, 'r', encoding='utf-8') as f:
        data_list = json.load(f)
    
    output_file = 'pottery_instruction_data.jsonl'
    valid_count = 0
    nan_count = 0
    
    print("🚀 开始解析原始数据，构建大模型指令微调教材...")
    
    with open(output_file, 'w', encoding='utf-8') as out_f:
        for item in tqdm(data_list):
            culture = item.get('culture')
            
            # 过滤掉 NaN 的盲盒文物（我们把它们留到最后去考大模型）
            if pd.isna(culture) or str(culture).strip().lower() in ['nan', 'none', '']:
                nan_count += 1
                continue
                
            # 提取文物的全部富文本特征
            name = item.get('name', '未知器型')
            era = item.get('era', '未知时代')
            description = item.get('description', '')
            images = item.get('images', [])
            
            if not description or not images:
                continue
                
            # 核心创新：构建结构化的考古学鉴定报告 Target！
            target_output = (
                f"【鉴定报告】\n"
                f"文化归属：{culture}\n"
                f"时代：{era}\n"
                f"器物名称：{name}\n"
                f"形制与纹饰特征：{description}"
            )
            
            # 针对这件文物的每一张照片，都生成一条问答对（数据扩增法宝）
            for img_path in images:
                # 注意：如果你的 img_path 带有 Windows 的 "F:\\"，
                # 在 Linux 服务器上需要替换为相对路径。
                # 假设图片都在当前目录下，或者你的代码之前已经处理过：
                linux_img_path = img_path.replace('\\', '/')
                
                instruction = "你是一位精通中国新石器及青铜时代彩陶的考古专家。请仔细鉴赏这张图片中的彩陶实物，输出一份包含其文化归属、时代、器型以及详细形制纹饰特征的专业鉴定报告。"
                
                # 组装成 LMM 接受的格式
                record = {
                    "image": linux_img_path, # 提供图片路径
                    "instruction": instruction, # 提示词
                    "output": target_output # 期望大模型一字不差生成的标准答案
                }
                
                # 写入 JSONL 文件
                out_f.write(json.dumps(record, ensure_ascii=False) + '\n')
                valid_count += 1

    print(f"\n✅ 数据集转换完美收官！")
    print(f"🎯 共生成高质量图文问答对: {valid_count} 条 (利用了多视图特性)。")
    print(f"📦 成功跳过未知(NaN)文物: {nan_count} 件 (留作后续盲测)。")
    print(f"📁 最终大模型教材已保存为: {output_file}")

if __name__ == "__main__":
    build_instruction_dataset()