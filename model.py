# -*- coding: utf-8 -*-
"""
model.py —— 卷积神经网络（CNN）的结构定义

为什么单独放一个文件？
    原项目在 mn.py（训练脚本）和 app.py（网页应用）里各写了一份 DigitCNN，
    两份代码必须一字不差，否则 app.py 加载训练好的权重时会报
    "size mismatch" 之类的错误。改成共用一份之后，改结构只动这一个地方，
    训练和应用永远是一致的。

输入张量形状：(batch, 1, 28, 28)
    batch —— 一次喂进网络的图片数量
    1     —— 灰度图只有 1 个通道（彩色图是 3）
    28×28 —— MNIST 图片的宽高

输出张量形状：(batch, 10)
    10 个数字分别代表“这张图是 0、1、2……9”的得分（logits）。
    注意这里是原始得分而不是概率，概率要再过一层 softmax 才得到。
"""

import torch.nn as nn


class DigitCNN(nn.Module):
    """手写数字分类用小 CNN：2 个卷积块 + 2 层全连接，参数量约 20 万。"""

    def __init__(self):
        super().__init__()

        # nn.Sequential 就是“按顺序执行”的流水线，数据从第一层流到最后一层。
        self.net = nn.Sequential(
            # ---------- 第 1 个卷积块 ----------
            # 卷积：用 16 个 3×3 的小窗口在图上滑动，每个窗口学一种局部笔画特征
            #       输入 1 通道，输出 16 通道（即提取 16 种特征图）
            # padding=1：在图片四周补一圈 0，保证卷积后尺寸不变（仍是 28×28）
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),  # 激活函数：把负数压成 0，给网络加上“非线性”，否则多层等于一层
            nn.MaxPool2d(2),  # 池化：每 2×2 取最大值，尺寸 28×28 → 14×14

            # ---------- 第 2 个卷积块 ----------
            # 在 16 张特征图的基础上再提取 32 种更抽象的特征（拐角、交叉、封闭圈等）
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 14×14 → 7×7

            # ---------- 分类头 ----------
            nn.Flatten(),  # 把 32 张 7×7 的特征图拉平成一维：32×7×7 = 1568 个数
            nn.Linear(32 * 7 * 7, 128),  # 全连接：1568 → 128，相当于把特征汇总
            nn.ReLU(),
            nn.Linear(128, 10),  # 全连接：128 → 10，输出 10 个数字的得分
        )

    def forward(self, x):
        """前向传播：定义数据怎么从输入流到输出。"""
        return self.net(x)


if __name__ == "__main__":
    # 直接运行 python model.py 可以打印结构并核算参数量，方便写报告
    import torch

    m = DigitCNN()
    print(m)
    total = sum(p.numel() for p in m.parameters())
    print(f"\n可训练参数总数：{total:,}")
    # 用一个假的 batch 走一遍，确认输出形状是 (1, 10)
    print("输出形状：", m(torch.zeros(1, 1, 28, 28)).shape)