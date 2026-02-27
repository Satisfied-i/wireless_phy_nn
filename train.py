"""
神经网络训练脚本
"""
import numpy as np
import tensorflow as tf
from model import ConvAutoencoder  # 稍后修改model.py
from utils import generate_bits, modulate_bpsk
from channel import AWGNChannel
import matplotlib.pyplot as plt
import matplotlib
# 设置字体为支持中文的默认字体（如SimHei黑体）
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
# 解决保存图像时负号‘-’显示为方块的问题
matplotlib.rcParams['axes.unicode_minus'] = False

def prepare_dataset(num_samples=10000, bit_length=100):
    """准备训练数据集"""
    X_train, Y_train = [], []
    
    for _ in range(num_samples):
        # 生成随机比特
        bits = generate_bits(bit_length)
        # BPSK调制
        symbols = modulate_bpsk(bits)
        # 作为输入和目标（自编码器）
        X_train.append(bits)
        Y_train.append(bits)  # 目标是重建原始比特
    
    return (np.array(X_train, dtype=np.float32), 
            np.array(Y_train, dtype=np.float32))

def train_model():
    print("准备训练数据...")
    X_train, Y_train = prepare_dataset(num_samples=5000, bit_length=100)
    
    print(f"数据形状: X={X_train.shape}, Y={Y_train.shape}")
    
    # 创建模型
    model = ConvAutoencoder(input_length=100, k=2)
    
    # 编译模型
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("开始训练...")
    history = model.fit(
        X_train, Y_train,
        batch_size=32,
        epochs=10,
        validation_split=0.2,
        verbose=1
    )
    
    # 保存模型
    # 使用SavedModel格式，并设置 save_traces=False 来避免未追踪函数的警告
    model.save('models/conv_autoencoder', save_format='tf', save_traces=False)
    print("模型已以SavedModel格式保存至 models/conv_autoencoder/ 文件夹")

    model.save_weights('models/trained_model_weights.h5')
    print("模型权重已单独保存为 ‘trained_model_weights.h5‘。")
    
    # 绘制训练曲线
    plt.figure(figsize=(12, 4))
    
    plt.subplot(1, 2, 1)
    plt.plot(history.history['loss'], label='训练损失')
    plt.plot(history.history['val_loss'], label='验证损失')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('训练损失曲线')
    
    plt.subplot(1, 2, 2)
    plt.plot(history.history['accuracy'], label='训练准确率')
    plt.plot(history.history['val_accuracy'], label='验证准确率')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.title('训练准确率曲线')
    
    plt.tight_layout()
    plt.savefig('training_history.png')
    plt.show()
    
    return model, history

if __name__ == "__main__":
    import os
    os.makedirs('models', exist_ok=True)
    
    model, history = train_model()