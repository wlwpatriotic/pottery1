import json
import re

def main():
    print("🌳 正在扫描 label_maps.json 并构建考古学分类树草稿...")
    
    # 1. 加载我们之前训练时生成的类别字典
    with open('label_maps.json', 'r', encoding='utf-8') as f:
        label_maps = json.load(f)
    culture2id = label_maps['culture2id']
    
    super_classes = {}
    culture_to_super = {}
    super_id_counter = 0
    
    # 2. 自动匹配规则：寻找公共前缀（如“仰韶文化”、“马家窑文化”）
    for culture in culture2id.keys():
        # 提取核心文化名称（例如把“马家窑文化半山期”提取出“马家窑文化”）
        match = re.search(r'(.+?文化|.+?类型|.+?遗址|.+?期)', culture)
        if match:
            super_name = match.group(1)
        else:
            super_name = culture # 如果匹配不到，就自己成一派
            
        # 3. 分配大类 ID
        if super_name not in super_classes:
            super_classes[super_name] = super_id_counter
            super_id_counter += 1
            
        # 4. 记录 小类ID -> 大类ID 的映射关系
        culture_id = culture2id[culture]
        super_id = super_classes[super_name]
        
        culture_to_super[culture_id] = {
            "culture_name": culture,
            "super_id": super_id,
            "super_name": super_name
        }

    # 5. 保存结果
    output_data = {
        "super_classes": super_classes,
        "mapping": culture_to_super
    }
    
    with open('culture_taxonomy.json', 'w', encoding='utf-8') as f:
        json.dump(output_data, f, ensure_ascii=False, indent=4)
        
    print(f"✅ 成功提取出 {len(super_classes)} 个考古学大类！")
    print("📁 族谱草稿已保存为: culture_taxonomy.json")

if __name__ == "__main__":
    main()