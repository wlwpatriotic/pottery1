import json
from collections import Counter, defaultdict
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================
# 解决中文显示问题
# ==============================

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ==============================
# 读取 JSON 数据
# ==============================

json_path = "pottery_dataset_index.json"

with open(json_path, "r", encoding="utf-8") as f:
    dataset = json.load(f)

# ==============================
# 1 数据集基本统计
# ==============================

print("========== 数据集基本信息 ==========")

total_objects = len(dataset)
total_images = sum(len(item["images"]) for item in dataset)
avg_images = total_images / total_objects

print(f"器物总数: {total_objects}")
print(f"图片总数: {total_images}")
print(f"平均每个器物图片数: {avg_images:.2f}")

# ==============================
# 2 文化类别统计
# ==============================

cultures = [item["culture"] for item in dataset]
culture_counts = Counter(cultures)

print("\n========== 文化类别统计 ==========")

for culture, count in culture_counts.most_common():
    print(f"{culture}: {count} 件")

df_culture = pd.DataFrame(
    culture_counts.most_common(),
    columns=["Culture", "Object_Count"]
)

plt.figure(figsize=(12,6))

plt.bar(df_culture["Culture"], df_culture["Object_Count"], edgecolor="black")

plt.title("彩陶文化类别分布")
plt.xlabel("文化类型")
plt.ylabel("器物数量")

plt.xticks(rotation=45)

for i,v in enumerate(df_culture["Object_Count"]):
    plt.text(i,v+2,str(v),ha="center")

plt.tight_layout()

plt.savefig("culture_distribution.png",dpi=300)

plt.show()

# ==============================
# 3 器物类型统计
# ==============================

names = [item["name"] for item in dataset]
name_counts = Counter(names)

print("\n========== 器物类型统计 ==========")

for name,count in name_counts.most_common():
    print(f"{name}: {count} 件")

df_name = pd.DataFrame(
    name_counts.most_common(),
    columns=["Name","Count"]
)

plt.figure(figsize=(12,6))

plt.bar(df_name["Name"],df_name["Count"],edgecolor="black")

plt.title("彩陶器物类型分布")
plt.xlabel("器物类型")
plt.ylabel("器物数量")

plt.xticks(rotation=45)

for i,v in enumerate(df_name["Count"]):
    plt.text(i,v+2,str(v),ha="center")

plt.tight_layout()

plt.savefig("pottery_type_distribution.png",dpi=300)

plt.show()

# ==============================
# 4 每个器物图片数量分布
# ==============================

image_counts = [len(item["images"]) for item in dataset]

image_distribution = Counter(image_counts)

print("\n========== 每个器物图片数量分布 ==========")

for img_num,obj_num in sorted(image_distribution.items()):
    print(f"{img_num} 张图片: {obj_num} 件器物")

df_img = pd.DataFrame(
    sorted(image_distribution.items()),
    columns=["Image_Num","Object_Count"]
)

plt.figure(figsize=(8,5))

plt.bar(df_img["Image_Num"],df_img["Object_Count"],edgecolor="black")

plt.title("每个器物图片数量分布")
plt.xlabel("图片数量")
plt.ylabel("器物数量")

plt.xticks(df_img["Image_Num"])

for i,v in enumerate(df_img["Object_Count"]):
    plt.text(df_img["Image_Num"][i],v+1,str(v),ha="center")

plt.tight_layout()

plt.savefig("image_per_object_distribution.png",dpi=300)

plt.show()

# ==============================
# 5 各文化图片数量统计
# ==============================

culture_image_counts = defaultdict(int)

for item in dataset:

    culture = item["culture"]
    img_num = len(item["images"])

    culture_image_counts[culture] += img_num

print("\n========== 各文化图片数量 ==========")

for culture,count in sorted(culture_image_counts.items(),key=lambda x:x[1],reverse=True):
    print(f"{culture}: {count} 张图片")

df_culture_img = pd.DataFrame(
    sorted(culture_image_counts.items(),key=lambda x:x[1],reverse=True),
    columns=["Culture","Image_Count"]
)

plt.figure(figsize=(12,6))

plt.bar(df_culture_img["Culture"],df_culture_img["Image_Count"],edgecolor="black")

plt.title("各文化图片数量分布")
plt.xlabel("文化类型")
plt.ylabel("图片数量")

plt.xticks(rotation=45)

for i,v in enumerate(df_culture_img["Image_Count"]):
    plt.text(i,v+5,str(v),ha="center")

plt.tight_layout()

plt.savefig("culture_image_distribution.png",dpi=300)

plt.show()

# ==============================
# 6 文化 × 器物类型 热力图
# （方法三：放大图尺寸）
# ==============================

culture_type_matrix = defaultdict(lambda: defaultdict(int))

for item in dataset:

    culture = item["culture"]
    name = item["name"]

    culture_type_matrix[culture][name] += 1

df_matrix = pd.DataFrame(culture_type_matrix).fillna(0)

print("\n========== 文化 × 器物类型矩阵 ==========")

print(df_matrix)

# 放大热力图尺寸
plt.figure(figsize=(28,14))

sns.heatmap(
    df_matrix,
    annot=True,
    fmt=".0f",
    cmap="YlGnBu",
    linewidths=0.5,
    annot_kws={"size":6}
)

plt.title("文化 × 器物类型分布热力图",fontsize=18)
plt.xlabel("文化类型",fontsize=14)
plt.ylabel("器物类型",fontsize=14)

plt.xticks(rotation=90,fontsize=8)
plt.yticks(rotation=0,fontsize=10)

plt.tight_layout()

plt.savefig("culture_type_heatmap.png",dpi=400)

plt.show()

print("\n========== 统计完成，图表已保存 ==========")