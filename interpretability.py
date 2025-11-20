import matplotlib.pyplot as plt
import re
import numpy as np

def parse_log_file(log_file_path):
    """
    从日志文件中解析所有需要的指标。
    此版本适配了贡献度在熵值下一行的情况。
    """
    epochs = []
    entropies = {'S1': [], 'S2': [], 'S3': []}
    contributions = {
        'conv1': [], 'stage1': [], 'conv2': [], 'stage2': [],
        'conv3': [], 'stage3_embed': [], 'stage3_trans': [], 'mlp_head': []
    }

    # 正则表达式
    epoch_entropy_pattern = re.compile(r"Epoch: \s*(\d+).*Entropies: S1=([\d.]+), S2=([\d.]+), S3=([\d.]+)")
    contrib_pattern = re.compile(r"Contributions: (.*)")

    try:
        with open(log_file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()

        i = 0
        while i < len(lines):
            line = lines[i]
            
            # 寻找包含 Epoch 和 Entropies 的行
            epoch_entropy_match = epoch_entropy_pattern.search(line)
            if epoch_entropy_match and "train_loss" in line:
                # 检查下一行是否存在且包含 Contributions
                if i + 1 < len(lines):
                    next_line = lines[i+1]
                    contrib_match = contrib_pattern.search(next_line)
                    
                    if contrib_match:
                        # --- 数据提取 ---
                        current_epoch = int(epoch_entropy_match.group(1))
                        
                        # 添加 Epoch 和 Entropies
                        epochs.append(current_epoch)
                        entropies['S1'].append(float(epoch_entropy_match.group(2)))
                        entropies['S2'].append(float(epoch_entropy_match.group(3)))
                        entropies['S3'].append(float(epoch_entropy_match.group(4)))

                        # 解析并添加 Contributions
                        contrib_str = contrib_match.group(1)
                        pairs = re.findall(r'([\w_]+)=([\d.]+)', contrib_str)
                        
                        # 先用None填充，确保所有模块都被考虑到
                        temp_contribs = {key: None for key in contributions}
                        for key, value in pairs:
                            if key in temp_contribs:
                                temp_contribs[key] = float(value)
                        
                        # 按顺序添加到主列表
                        for key in contributions:
                            contributions[key].append(temp_contribs[key])
                        
                        # 跳过下一行，因为它已经被处理了
                        i += 1
            i += 1

    except FileNotFoundError:
        print(f"错误: 未找到日志文件 '{log_file_path}'。")
        return None
    except Exception as e:
        print(f"读取或解析文件时发生错误: {e}")
        return None

    # 过滤掉可能因为解析不完整而产生的None值
    if not epochs or not all(v is not None for v in contributions['mlp_head']):
        print("未能在日志文件中找到任何有效的训练数据。请检查文件内容和格式。")
        return None

    return epochs, entropies, contributions

def plot_entropy(epochs, entropies):
    """绘制注意力熵的变化曲线。"""
    # 设置字体
    plt.rcParams['font.family'] = 'Times New Roman'
    
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(12, 8))

    plt.plot(epochs, entropies['S1'], marker='o', markersize=3, linestyle='-', label='Stage 1 Entropy (S1)')
    plt.plot(epochs, entropies['S2'], marker='s', markersize=3, linestyle='-', label='Stage 2 Entropy (S2)')
    plt.plot(epochs, entropies['S3'], marker='^', markersize=3, linestyle='-', label='Stage 3 Entropy (S3)')

    plt.title('Attention Entropy Evolution During Training', fontsize=32)
    plt.xlabel('Epoch', fontsize=24)
    plt.ylabel('Attention Entropy', fontsize=24)
    # 调整图例位置和字体大小，避免与曲线重叠
    plt.legend(fontsize=24, loc='lower right')
    plt.xlim(0, max(epochs) + 1)
    # 调整刻度字体大小
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True)
    plt.tight_layout()

    output_filename = 'attention_entropy_evolution.png'
    plt.savefig(output_filename, dpi=300)
    print(f"注意力熵曲线图已保存为 '{output_filename}'")
    plt.show()

def plot_contributions(epochs, contributions):
    """绘制各模块贡献度的变化曲线。"""
    # 设置字体
    plt.rcParams['font.family'] = 'Times New Roman'

    plt.style.use("seaborn-v0_8-whitegrid")
    plt.figure(figsize=(14, 9))

    # 使用对数尺度，因为stage3_trans的值远大于其他模块
    ax = plt.gca()
    ax.set_yscale('log')

    markers = ['o', 's', '^', 'D', 'v', 'p', '*', 'X']
    for i, (name, values) in enumerate(contributions.items()):
        plt.plot(epochs, values, marker=markers[i % len(markers)], markersize=4, linestyle='-', label=name)

    plt.title('Module Contribution Evolution During Training', fontsize=32)
    plt.xlabel('Epoch', fontsize=24)
    plt.ylabel('Contribution (L2 Norm Difference, Log Scale)', fontsize=24)
    # 调整图例位置和字体大小，避免与曲线重叠
    plt.legend(fontsize=20, loc='upper right', ncol=2)
    plt.xlim(0, max(epochs) + 1)
    # 调整刻度字体大小
    plt.xticks(fontsize=20)
    plt.yticks(fontsize=20)
    plt.grid(True, which="both", ls="--")
    plt.tight_layout()

    output_filename = 'module_contribution_evolution.png'
    plt.savefig(output_filename, dpi=300)
    print(f"模块贡献度曲线图已保存为 '{output_filename}'")
    plt.show()


if __name__ == '__main__':
    log_filename = '新建 文本文档.txt'
    
    parsed_data = parse_log_file(log_filename)

    if parsed_data:
        epochs, entropies, contributions = parsed_data
        
        # 绘制注意力熵图
        if all(len(v) > 0 for v in entropies.values()):
            plot_entropy(epochs, entropies)
        else:
            print("未能解析到足够的注意力熵数据，无法绘图。")

        # 绘制贡献度图
        if all(len(v) > 0 for v in contributions.values()):
            plot_contributions(epochs, contributions)
        else:
            print("未能解析到足够的贡献度数据，无法绘图。")