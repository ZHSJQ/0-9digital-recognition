# -*- coding: utf-8 -*-
"""
mn.py —— 训练手写数字识别模型（v0.1 初版）

用法：
    python mn.py
运行完成后会得到 mnist_cnn.pth。
"""

import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

# 只做 ToTensor：PIL 图片 → 0~1 的张量
transform = transforms.Compose([transforms.ToTensor()])


class DigitCNN(nn.Module):
    """手写数字分类用小 CNN。注意：app.py 里还单独写了一份同样的定义。"""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"使用设备：{device}")

    train_set = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    start = time.time()
    for epoch in range(1, 6):
        t0 = time.time()
        model.train()
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # 只打印最后一个 batch 的 loss
        print(f"第 {epoch} 轮 | 最后一个 batch 的 loss {loss.item():.4f} | 用时 {time.time() - t0:.1f}s")

    torch.save(model.state_dict(), "mnist_cnn.pth")
    print(f"训练完成，总用时 {time.time() - start:.1f}s，模型已保存为 mnist_cnn.pth")


if __name__ == "__main__":
    main()
