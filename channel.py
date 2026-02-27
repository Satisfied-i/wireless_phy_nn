
import numpy as np  # 导入数值计算库，用于处理数组和数学运算

class AWGNChannel:
    """加性高斯白噪声信道 - 最基础、最重要的信道模型"""
    def __init__(self):
        self.name = "AWGN Channel"  # 只是一个标识名字
    
    def transmit(self, signal, snr_db=10):
        """
        核心方法：给输入信号添加高斯白噪声。
        
        参数:
        signal : 输入信号（numpy数组），可以是实数或复数。例如BPSK调制的信号：[-1, 1, -1, ...]
        snr_db : 信噪比，单位是分贝(dB)。它衡量信号功率与噪声功率的比值。值越大，噪声越小，信道越好。
        
        返回:
        加了噪声后的信号。
        """
        # 1. 计算信号的平均功率。`np.abs(signal)**2` 是求每个信号值的模的平方（功率）。
        signal_power = np.mean(np.abs(signal)**2)
        
        # 2. 将分贝(dB)形式的信噪比转换为线性值。公式：线性值 = 10^(dB值/10)
        #    例如：snr_db=10dB -> snr_linear=10
        snr_linear = 10**(snr_db / 10.0)
        
        # 3. 根据信噪比定义计算噪声功率：噪声功率 = 信号功率 / 信噪比(线性值)
        noise_power = signal_power / snr_linear
        
        # 4. 生成高斯噪声。为什么公式这么复杂？
        #    - `np.sqrt(noise_power/2)`：因为噪声功率需要在实部和虚部（对于复数）或I/Q两路上平分。
        #    - `np.random.randn(*signal.shape)`：生成一个与signal形状相同的、符合标准高斯分布（均值为0，方差为1）的随机数数组。
        #    - 对于复数信号，需要分别生成实部和虚部两部分的噪声。
        noise = np.sqrt(noise_power / 2) * (
            np.random.randn(*signal.shape) + 1j * np.random.randn(*signal.shape)
        )
        
        # 5. 将噪声加到原始信号上，得到接收信号。
        return signal + noise

class RayleighChannel:
    """瑞利衰落信道 - 模拟信号经过多条路径到达接收端的情况（如城市环境中）"""
    def __init__(self, num_taps=3):
        # `num_taps`：信道抽头数，可以理解为信号有多少条主要的传播路径。
        self.num_taps = num_taps
    
    def transmit(self, signal, snr_db=10):
        """
        模拟多径衰落效应。
        过程：原始信号 -> 与多径信道卷积（模拟多径延时和叠加） -> 添加AWGN噪声。
        """
        # 1. 生成瑞利信道系数。每条路径的系数是一个复随机数，其实部和虚部都服从高斯分布。
        #    `/ np.sqrt(2)` 是为了让系数的平均功率归一化为1。
        h = (np.random.randn(self.num_taps) +
             1j * np.random.randn(self.num_taps)) / np.sqrt(2)
        
        # 2. 卷积：模拟信号在不同路径上的延时和叠加。
        #    `mode='same'` 确保卷积后的长度与输入信号相同。
        convolved = np.convolve(signal, h, mode='same')
        
        # 3. 在经历了衰落的信号上，再添加加性高斯白噪声。
        awgn = AWGNChannel()
        return awgn.transmit(convolved, snr_db)

# 测试代码：当直接运行这个文件时，会执行以下代码。
if __name__ == "__main__":
    print("测试信道模块...")
    # 创建一个AWGN信道实例
    channel = AWGNChannel()
    # 定义一个简单的测试信号：+1 和 -1 （典型的BPSK符号）
    test_signal = np.array([1+0j, -1+0j])
    # 在高信噪比(20dB)下传输
    result = channel.transmit(test_signal, snr_db=20)
    print(f"输入: {test_signal}")
    print(f"输出（带微弱噪声）: {result}")
    # 你会发现输出与输入非常接近，但实部和虚部都有了极小的随机变化。