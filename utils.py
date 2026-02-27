import numpy as np
import matplotlib.pyplot as plt  # 绘图库

# ===== 第一部分：核心通信处理函数 =====
def generate_bits(num_bits):
    """数据源：生成随机的二进制比特序列 (0或1)。"""
    # `np.random.randint(0, 2, ...)` 生成一个由0和1组成的随机数组。
    return np.random.randint(0, 2, num_bits)

def modulate_bpsk(bits):
    """调制器：将二进制比特 (0,1) 映射为BPSK符号 (-1,+1)。"""
    # 通信原理：0用-1（相位180°）表示，1用+1（相位0°）表示。
    # `bits.astype(float)` 将整数转换为浮点数以便进行数学运算。
    # `2 * bits - 1` 实现了映射：0->-1, 1->+1。
    return 2 * bits.astype(float) - 1

def demodulate_bpsk(signal):
    """解调器：将接收到的BPSK符号 (-1,+1的变形) 解调回二进制比特。"""
    # 对于BPSK，判决门限是0。接收信号的实部大于0判为1，小于等于0判为0。
    # `np.real(signal)` 取信号的实部（如果信号因噪声变成复数）。
    # `(np.real(signal) > 0)` 生成一个布尔数组。
    # `.astype(int)` 将布尔值（True/False）转换为整数（1/0）。
    return (np.real(signal) > 0).astype(int)

def calculate_ber(bits_original, bits_received):
    """性能评估：计算误比特率 (Bit Error Rate, BER)。"""
    # `bits_original != bits_received` 逐元素比较，得到布尔数组（True表示出错）。
    # `np.sum()` 计算True的个数，即错误比特数。
    # 除以总比特数 `len(bits_original)` 得到误码率。
    errors = np.sum(bits_original != bits_received)
    return errors / len(bits_original)


# ===== 第二部分：可视化函数 =====
def plot_constellation(signal, title="星座图"):
    """
    绘制信号星座图。
    星座图是通信中最重要的可视化工具之一，它将每个信号样本显示在复平面（I-Q平面）上。
    横轴(I)代表实部（同相分量），纵轴(Q)代表虚部（正交分量）。
    对于纯净的BPSK，所有点应集中在(-1,0)和(+1,0)两点。加入噪声后，点会分散成两团。
    """
    plt.figure(figsize=(6, 6))  # 创建一个6x6英寸的正方形图形
    # 散点图：x=实部， y=虚部
    # `alpha=0.6` 设置点透明度，`s=10` 设置点的大小。
    plt.scatter(np.real(signal), np.imag(signal), alpha=0.6, s=10)
    # 画出I轴和Q轴的参考线
    plt.axhline(y=0, color='k', linestyle=':', alpha=0.3)  # 水平线
    plt.axvline(x=0, color='k', linestyle=':', alpha=0.3)  # 垂直线
    plt.grid(True, alpha=0.3)  # 添加网格
    plt.xlabel("In-phase (I)")  # 横轴标签
    plt.ylabel("Quadrature (Q)")  # 纵轴标签
    plt.title(title)  # 图形标题
    plt.axis('equal')  # 确保横纵轴比例相同，防止图形被拉伸
    plt.show()  # 显示图形

def plot_ber_curve(snr_values, ber_values, label="仿真结果"):
    """
    绘制BER性能曲线。这是评估和比较通信系统性能的核心图表。
    横轴是SNR(dB)，纵轴是BER。由于BER变化范围极大（从1到10^-5），
    通常使用对数坐标（semilogy）来显示，以便观察其指数下降的趋势。
    """
    plt.figure(figsize=(10, 6))
    # `'o-'` 表示用圆圈标记点并用线连接。`linewidth=2` 设置线宽。
    plt.semilogy(snr_values, ber_values, 'o-', linewidth=2, label=label)
    plt.grid(True, which="both", alpha=0.3)  # 同时显示主网格和次网格
    plt.xlabel("SNR (dB)")
    plt.ylabel("Bit Error Rate (BER)")
    plt.title("BER vs SNR 性能曲线")
    plt.legend()  # 显示图例
    plt.show()


# ===== 第三部分：模块自测试 =====
if __name__ == "__main__":
    # 当直接运行此文件时，测试上述函数是否正常工作。
    bits = generate_bits(1000)
    print(f"生成 {len(bits)} 个比特")
    print(f"前10个比特: {bits[:10]}")
    
    modulated = modulate_bpsk(bits)
    print(f"调制后前5个符号: {modulated[:5]}")
    
    demodulated = demodulate_bpsk(modulated)
    print(f"解调后前10个比特: {demodulated[:10]}")
    
    ber = calculate_ber(bits, demodulated)
    print(f"无误噪时BER: {ber} (应该为0.0)")