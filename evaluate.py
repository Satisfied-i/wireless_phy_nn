"""
evaluate.py - 通信系统性能对比评估脚本
目标：对比传统BPSK与训练的神经网络自编码器在不同SNR下的性能。
"""
import numpy as np
import matplotlib.pyplot as plt
import json
import os
import tensorflow as tf
import matplotlib
# 设置字体为支持中文的默认字体（如SimHei黑体）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
# 解决保存图像时负号‘-’显示为方块的问题
matplotlib.rcParams['axes.unicode_minus'] = False

from channel import AWGNChannel
from utils import generate_bits, modulate_bpsk, demodulate_bpsk, calculate_ber

def simulate_bpsk(snr_db, num_bits=20000):
    """
    仿真传统的BPSK通信链路。
    这是你的性能基准。
    """
    # 1. 生成随机比特序列
    tx_bits = generate_bits(num_bits)
    # 2. BPSK调制 (0-> -1, 1-> +1)
    tx_signal = modulate_bpsk(tx_bits)
    # 3. 通过AWGN信道
    channel = AWGNChannel()
    rx_signal = channel.transmit(tx_signal, snr_db)
    # 4. 解调
    rx_bits = demodulate_bpsk(rx_signal)
    # 5. 计算误比特率(BER)
    ber = calculate_ber(tx_bits, rx_bits)
    return ber

def simulate_neural(model, snr_db, num_bits=20000):
    """
    使用训练好的神经网络自编码器进行仿真。
    注意：我们在此函数内部模拟信道，便于灵活控制SNR。
    """
    # 1. 生成随机比特作为输入 (范围 [0， 1])
    input_bits = generate_bits(num_bits).astype(np.float32)
    
    # 2. 使用神经网络进行“编码-解码” —— 【修改核心部分】
    # 模型被训练为处理固定长度(例如100)的输入，因此我们需要分批处理。
    chunk_size = 100  # 必须与模型训练时的 input_length 一致！
    num_chunks = num_bits // chunk_size
    # 确保生成的比特数能被 chunk_size 整除
    input_bits = input_bits[:num_chunks * chunk_size]
    
    # 将长序列重塑为多个批次 (batch_size, chunk_size)
    # 例如 10000 bit -> (100， 100)
    batched_input = input_bits.reshape(-1, chunk_size)
    
    # 进行批量预测
    predictions = model.predict(batched_input, verbose=0)
    
    # 将预测结果重新平铺回一维序列
    predictions_flat = predictions.flatten()
    
    # 3. 将模型的输出（概率值）转换为硬判决比特 (0或1)
    predicted_bits_clean = (predictions_flat > 0.5).astype(np.int32)
    
    # 4. 模拟“无线信道”对模型输出的影响
    # 思路：将模型输出的“理想波形”通过一个实际的AWGN信道。
    # a) 将比特映射回BPSK符号以便传输
    tx_signal_from_net = modulate_bpsk(predicted_bits_clean)
    # b) 通过指定SNR的AWGN信道
    channel = AWGNChannel()
    rx_signal = channel.transmit(tx_signal_from_net, snr_db)
    # c) 解调
    final_rx_bits = demodulate_bpsk(rx_signal)
    
    # 5. 计算BER：比较“原始输入比特”和“经神经网络处理并过信道后的最终接收比特”
    ber = calculate_ber(input_bits, final_rx_bits)
    return ber

def main():
    """主评估函数"""
    print("=" * 70)
    print("神经网络通信系统 vs 传统BPSK - 性能对比评估")
    print("=" * 70)
    
    # ========== 1. 参数设置 ==========
    #snr_range = np.arange(-2, 13, 2)  # SNR测试范围：-2dB 到 11dB
    #num_bits_per_snr = 50000          # 每个SNR点使用的比特数（越多结果越平滑，但越慢）
#简单数据
    snr_range = np.arange(0, 5, 2)
    num_bits_per_snr = 10000

    results = {
        'snr_db': snr_range.tolist(),
        'bpsk_ber': [],
        'neural_ber': []
    }
    
    # ========== 2. 构建模型并加载训练好的权重 ==========
    model = None
    weights_path = 'models/trained_model_weights.h5'  # 这是 train.py 保存的权重文件
    
    print("\n[步骤1/3] 构建模型结构并加载训练权重...")
    
    # 1. 从 model.py 导入你的模型类并创建实例
    from model import ConvAutoencoder
    model = ConvAutoencoder(input_length=100, k=2)
    
    # 2. 必须用一次输入“构建”模型，才能加载权重
    dummy_input = tf.constant(np.random.randn(1, 100).astype(np.float32))
    _ = model(dummy_input)  # 这行调用了模型，完成了构建
    print("   ✅ 模型结构创建成功。")
    
    # 3. 加载训练好的权重
    try:
        model.load_weights(weights_path)
        print(f"   ✅ 成功加载训练好的权重文件: {weights_path}")
    except Exception as e:
        print(f"   ❌ 错误：无法加载权重文件 '{weights_path}'")
        print(f"   详细错误: {e}")
        print("\n   可能的原因：")
        print("   1. 请确保已运行 'python train.py' 并成功生成权重文件。")
        print("   2. 请检查文件路径是否正确。")
        # 如果加载失败，可以选择退出或使用随机权重继续（但结果无意义）
        print("   评估即将终止，请先解决权重文件问题。")
        return  # 直接退出 main 函数
    
    # ========== 3. 执行性能仿真 ==========
    print(f"\n[步骤2/3] 开始性能仿真 (每个SNR点使用 {num_bits_per_snr} 个比特)...")
    print("SNR(dB) | BPSK_BER      | Neural_BER     | 增益 (BPSK/Neural)")
    print("-" * 65)
    
    for i, snr_db in enumerate(snr_range):
        # 仿真传统BPSK
        bpsk_ber = simulate_bpsk(snr_db, num_bits_per_snr)
        # 仿真神经网络系统
        neural_ber = simulate_neural(model, snr_db, num_bits_per_snr)
        
        # 存储结果
        results['bpsk_ber'].append(float(bpsk_ber))
        results['neural_ber'].append(float(neural_ber))
        
        # 计算并打印当前SNR点的“增益”（简单比例）
        gain = bpsk_ber / neural_ber if neural_ber > 0 else float('inf')
        print(f"{snr_db:>6}  | {bpsk_ber:.4e}  | {neural_ber:.4e}  | {gain:.2f}")
    
    # ========== 4. 结果可视化与保存 ==========
    print("\n[步骤3/3] 生成性能对比图...")
    
    plt.figure(figsize=(12, 8))
    
    # 绘制BER曲线 (对数坐标)
    plt.semilogy(results['snr_db'], results['bpsk_ber'], 'b-o', 
                 linewidth=2.5, markersize=9, label='传统 BPSK (基准)', base=10)
    plt.semilogy(results['snr_db'], results['neural_ber'], 'r-s', 
                 linewidth=2.5, markersize=9, label='神经网络自编码器', base=10)
    
    # 图表美化
    plt.grid(True, which="both", ls="--", alpha=0.7)
    plt.xlabel('信噪比 (SNR) [dB]', fontsize=14)
    plt.ylabel('误比特率 (BER)', fontsize=14)
    plt.title('无线通信物理层性能对比：传统BPSK vs 神经网络自编码器', fontsize=16, pad=20)
    plt.legend(fontsize=13)
    plt.ylim([max(1e-5, 0.5 * np.min(results['neural_ber'])), 1]) # 自动调整Y轴范围
    
    # 在图上标注关键信息
    plt.figtext(0.02, 0.02, f'每点比特数: {num_bits_per_snr}', 
                fontsize=9, style='italic', color='gray')
    
    # 保存图表
    plot_filename = 'performance_comparison.png'
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"   ✅ 对比图已保存: {plot_filename}")
    
    # 保存原始数据为JSON文件，便于后期分析
    data_filename = 'performance_results.json'
    with open(data_filename, 'w') as f:
        json.dump(results, f, indent=4)
    print(f"   ✅ 原始数据已保存: {data_filename}")
    
    plt.show()
    
    print("\n" + "=" * 70)
    print("评估完成！")
    print("=" * 70)
    print(f"结果文件: {plot_filename}, {data_filename}")
    print("下一步：分析曲线。神经网络曲线在低SNR下低于BPSK曲线即表示有增益。")

if __name__ == "__main__":
    # 如果图形不显示，可以尝试取消下面两行的注释
    # import matplotlib
    # matplotlib.use('TkAgg')  # 或 'Qt5Agg'
    
    main()