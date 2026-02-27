import tensorflow as tf
from tensorflow.keras import layers, Model

class ConvAutoencoder(tf.keras.Model):
    """基于论文的卷积自编码器"""
    def __init__(self, input_length=100, k=2):
        super(ConvAutoencoder, self).__init__()
        self.input_length = input_length
        self.k = k  # 每个符号的比特数
        
        # 编码器（发射机）
        self.encoder = tf.keras.Sequential([
            # 输入: (batch, input_length, 1)
            layers.Reshape((input_length, 1)),
            
            # 第一卷积层：压缩长度
            layers.Conv1D(filters=16, kernel_size=k, strides=k, padding='same',
                         activation='relu'),
            
            # 第二卷积层：增加特征维度
            layers.Conv1D(filters=32, kernel_size=3, padding='same',
                         activation='relu'),
            
            # 第三卷积层：进一步处理
            layers.Conv1D(filters=2, kernel_size=3, padding='same',
                         activation='tanh'),  # 输出I/Q两路
            
            layers.Flatten()
        ])
        
        # 解码器（接收机）
        # 解码器（接收机）
        self.decoder = tf.keras.Sequential([
            # 重塑为 (batch, input_length/k, 2)
            layers.Reshape((input_length//k, 2)),

            # 第一层反卷积：将长度从 50 上采样回 100，同时减少通道数
            layers.Conv1DTranspose(filters=32, kernel_size=k, strides=k, padding='same',
                                  activation='relu'),
            # 注意：这里strides=k，实现了长度加倍 (50 * 2 = 100)

            # 后续处理层
            layers.Conv1D(filters=16, kernel_size=3, padding='same', activation='relu'),

            # 最后一层：输出通道为1，代表每个时间点对应一个重建的比特概率值
            layers.Conv1D(filters=1, kernel_size=3, padding='same', activation='sigmoid'),

            # 压平输出，形状应为 (batch, 100)
            layers.Flatten()
        ])
    
    # 修改 call 方法，添加装饰器和输入签名
    @tf.function(input_signature=[tf.TensorSpec(shape=[None, 100], dtype=tf.float32)])
    def call(self, inputs):
        encoded = self.encoder(inputs)
        decoded = self.decoder(encoded)
        return decoded

    # 可选但推荐：同时定义 get_config 方法
    def get_config(self):
        base_config = super().get_config()
        config = {
            'input_length': self.input_length,
            'k': self.k,
        }
        return {**base_config, **config}

    @classmethod
    def from_config(cls, config):
        # 确保正确地从配置创建实例
        return cls(**config)
    
    def channel_simulation(self, encoded, snr_db=10):
        """模拟信道效果（可后续完善）"""
        # 将编码输出拆分为I/Q两路
        batch_size = tf.shape(encoded)[0]
        reshaped = tf.reshape(encoded, [batch_size, -1, 2])
        
        # I路和Q路
        i_components = reshaped[:, :, 0]
        q_components = reshaped[:, :, 1]
        
        # 组合为复数信号
        complex_signal = tf.complex(i_components, q_components)
        
        # 这里可以添加噪声、衰落等
        # 暂时直接返回
        return complex_signal
    
    def summary(self):
        print("="*50)
        print("卷积自编码器结构")
        print("="*50)
        print("编码器:")
        self.encoder.summary()
        print("\n解码器:")
        self.decoder.summary()

def test_conv_autoencoder():
    print("测试卷积自编码器...")
    
    # 创建模型
    model = ConvAutoencoder(input_length=100, k=2)
    
    # 构建模型
    dummy_input = tf.random.normal([4, 100])  # batch=4, 100个比特
    output = model(dummy_input)
    
    print(f"\n输入形状: {dummy_input.shape}")
    print(f"输出形状: {output.shape}")
    
    # 显示模型结构
    model.summary()
    
    print("\n✅ 卷积自编码器测试通过！")
    return model

if __name__ == "__main__":
    test_conv_autoencoder()