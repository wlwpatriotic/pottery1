import matplotlib.pyplot as plt

def plot_learning_curves():
    # 这是你刚才跑出来的真实测试集准确率数据！
    epochs = list(range(1, 21))
    
    acc_culture = [40.53, 55.40, 63.54, 67.01, 66.80, 68.84, 72.10, 69.45, 70.26, 69.45, 
                   73.52, 74.13, 72.51, 74.95, 73.52, 71.89, 70.67, 73.52, 70.67, 70.67]
                   
    acc_name = [75.56, 77.19, 79.63, 82.08, 80.45, 80.24, 81.06, 81.67, 82.08, 79.63, 
                81.87, 82.69, 80.24, 82.08, 80.65, 82.48, 81.47, 80.86, 82.28, 82.28]

    plt.figure(figsize=(10, 6))
    
    # 绘制两条曲线
    plt.plot(epochs, acc_culture, marker='o', linestyle='-', color='b', label='Culture Accuracy (Max: 74.95%)')
    plt.plot(epochs, acc_name, marker='s', linestyle='-', color='r', label='Name Accuracy (Max: 82.69%)')

    # 标记巅峰时刻
    plt.axvline(x=14, color='gray', linestyle='--', alpha=0.7)
    plt.text(14.2, 50, 'Epoch 14\n(Best Culture Acc)', color='gray')

    plt.title('Validation Accuracy over Epochs (Zero-Shot on Unseen Data)')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy (%)')
    plt.xticks(epochs)
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.legend(loc='lower right')
    
    # 保存为高清图片
    plt.savefig('learning_curves.png', dpi=300, bbox_inches='tight')
    print("✅ 学习曲线已生成并保存为：learning_curves.png")

if __name__ == "__main__":
    plot_learning_curves()