import numpy as np
import matplotlib.pyplot as plt
import matplotlib
# 设置字体为支持中文的默认字体（如SimHei黑体）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
# 解决保存图像时负号‘-’显示为方块的问题
matplotlib.rcParams['axes.unicode_minus'] = False
# 导入我们自己写的模块
from channel import AWGNChannel, RayleighChannel
from utils import (generate_bits, modulate_bpsk, demodulate_bpsk,
                   calculate_ber, plot_constellation, plot_ber_curve)

def test_environment():
    """开场的环境检查，确保所有必要的库都已正确安装。"""
    print("=" * 60)
    print("无线通信物理层神经网络项目")
    print("=" * 60)
    # 尝试导入TensorFlow，如果成功说明环境准备就绪，可以为第二阶段做铺垫。
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow {tf.__version__} (为第二阶段神经网络准备)")
    except:
        print("❌ TensorFlow 未安装，将跳过神经网络部分")
    # 打印已确认安装的核心库版本
    print(f"✅ NumPy {np.__version__}")
    print(f"✅ Matplotlib {plt.matplotlib.__version__}")
    print("环境测试完成！")

def simulate_bpsk_system():
    """
    核心仿真函数：在不同的信噪比(SNR)下，运行完整的BPSK通信链路，
    并计算其误码率(BER)，最后绘制图表。
    """
    print("\n" + "=" * 60)
    print("BPSK系统仿真 - AWGN信道")
    print("=" * 60)
    
    # === 参数设置 ===
    num_bits = 10000        # 每次仿真使用的比特数，越大结果越平滑统计越准，但耗时越长。
    # 信噪比范围：从0dB到12dB，步长为2dB。这模拟了从极差到较好的信道条件。
    snr_values = np.arange(0, 13, 2)
    
    channel = AWGNChannel()  # 实例化一个AWGN信道对象
    ber_results = []         # 空列表，用于存储每个SNR下计算出的BER
    
    # === 主仿真循环 ===
    for snr_db in snr_values:
        # 1. 发射端：生成数据 -> 调制
        tx_bits = generate_bits(num_bits)
        tx_signal = modulate_bpsk(tx_bits)  # 得到一串BPSK符号，例如 [+1, -1, +1, ...]
        
        # 2. 信道传输：将调制后的信号送入信道，添加噪声。
        rx_signal = channel.transmit(tx_signal, snr_db)
        
        # 3. 接收端：解调 -> 恢复比特
        rx_bits = demodulate_bpsk(rx_signal)
        
        # 4. 性能评估：比较发送和接收的比特，计算误码率。
        ber = calculate_ber(tx_bits, rx_bits)
        ber_results.append(ber)  # 将结果存入列表
        
        # 在终端打印本次仿真的结果
        print(f"SNR = {snr_db:2d} dB  |  BER = {ber:.6f}")
        
        # 5. 可视化（仅针对SNR=0dB的情况）：看一下噪声最大时星座图变成什么样。
        if snr_db == 0:
            plot_constellation(rx_signal[:1000], f"BPSK星座图 (SNR={snr_db}dB)")
    
    # === 仿真结束，绘制总性能曲线 ===
    # 将所有SNR和对应的BER绘制成曲线，这是评估系统性能的标准方式。
    plot_ber_curve(snr_values, ber_results, "BPSK仿真")
    return ber_results

def main_menu():
    """提供一个简单的文本菜单，让用户选择要执行的功能。"""
    test_environment()  # 程序启动先检查环境
    
    while True:  # 无限循环，直到用户选择退出
        print("\n" + "=" * 60)
        print("主菜单")
        print("=" * 60)
        print("1. 运行BPSK系统仿真 (AWGN信道)")
        print("2. 运行BPSK系统仿真 (瑞利衰落信道)")
        print("3. 测试神经网络模型")
        print("4. 退出")
        
        choice = input("\n请选择 (1-4): ").strip()  # 获取用户输入
        
        if choice == "1":
            simulate_bpsk_system()  # 执行我们上面详细讲的函数
        elif choice == "2":
            # （预留功能）瑞利衰落的仿真逻辑与AWGN类似，只是换一个信道模型。
            print("瑞利衰落信道仿真将在后续添加...")
        elif choice == "3":
            # （预留功能）跳到第二阶段的神经网络测试。
            print("神经网络模型将在后续添加...")
        elif choice == "4":
            print("再见！")
            break  # 跳出循环，程序结束
        else:
            print("无效选择，请重试。")

if __name__ == "__main__":
    # 有些环境下matplotlib的图形后端可能需要特别指定才能弹出窗口。
    # 如果图形不显示，可以尝试取消下面这行的注释。
    # import matplotlib
    # matplotlib.use('TkAgg')  # 或 'Qt5Agg'
    
    # 程序入口：启动主菜单
    main_menu()