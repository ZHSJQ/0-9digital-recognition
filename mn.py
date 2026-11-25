# -*- coding: utf-8 -*-
"""
mn.py —— 训练手写数字识别模型

用法：
    python mn.py                    # 默认训练 5 轮
    python mn.py --epochs 8         # 训练 8 轮
    python mn.py --batch-size 128   # 改批大小
运行完成后会得到：
    mnist_cnn.pth   训练过程中验证集表现最好的那一轮权重
    history.json    每一轮的损失与准确率（画训练曲线用）
"""

import argparse
import json
import time

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, random_split

from model import DigitCNN  # 与网页应用共用同一份模型结构

# ---------------------------------------------------------------- #
# 1. 数据准备
# ---------------------------------------------------------------- #
# MNIST 官方统计的均值和标准差，用它们做归一化，让每个像素大致落在 0 附近。
# 训练和预测必须用同一组数值，否则等于拿一张“亮度和原来不一样”的图去识别。
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)

transform = transforms.Compose([
    transforms.ToTensor(),                       # PIL 图片 → 张量，并把 0~255 压到 0~1
    transforms.Normalize(MNIST_MEAN, MNIST_STD),  # 再标准化：(x - 均值) / 标准差
])


def build_loaders(batch_size=64, data_root="./data"):
    """下载（或读取本地缓存）MNIST，并切成训练 / 验证 / 测试三份。

    训练集 60000 张：模型用来学习的
    验证集  5000 张：从训练集里划出来，每轮结束后考一次，用来挑“最好的一轮”
    测试集 10000 张：全程不参与训练，最后只用一次，作为最终成绩
    """
    full_train = torchvision.datasets.MNIST(
        root=data_root, train=True, download=True, transform=transform
    )
    test_set = torchvision.datasets.MNIST(
        root=data_root, train=False, download=True, transform=transform
    )

    # 固定随机种子，保证每次划分出来的验证集是同一批图片，实验才可复现
    gen = torch.Generator().manual_seed(42)
    train_set, val_set = random_split(full_train, [55000, 5000], generator=gen)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=512, shuffle=False)
    test_loader = DataLoader(test_set, batch_size=512, shuffle=False)
    return train_loader, val_loader, test_loader


# ---------------------------------------------------------------- #
# 2. 单轮训练 / 评估的工具函数
# ---------------------------------------------------------------- #
def train_one_epoch(model, loader, criterion, optimizer, device):
    """跑完一整轮训练，返回这一轮的平均损失和训练集准确率。"""
    model.train()  # 切换到“训练模式”（会影响 Dropout、BatchNorm 等层的行为）
    total_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        outputs = model(images)              # 前向传播：算预测得分
        loss = criterion(outputs, labels)    # 计算损失：预测和标准答案差多少

        optimizer.zero_grad()  # 清空上一步残留的梯度（不清会累加，等于越走越野）
        loss.backward()        # 反向传播：算出每个参数该往哪个方向调
        optimizer.step()       # 按优化器规则真正更新参数

        total_loss += loss.item() * images.size(0)  # 乘回样本数，最后算加权平均
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)

    return total_loss / total, correct / total


@torch.no_grad()  # 评估阶段不需要梯度，关掉能省内存也能加速
def evaluate(model, loader, device):
    """在给定数据集上评估，返回准确率。"""
    model.eval()  # 切换到“评估模式”
    correct, total = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        correct += (outputs.argmax(1) == labels).sum().item()
        total += images.size(0)
    return correct / total


# ---------------------------------------------------------------- #
# 3. 主流程
# ---------------------------------------------------------------- #
def main():
    parser = argparse.ArgumentParser(description="训练 MNIST 手写数字识别模型")
    parser.add_argument("--epochs", type=int, default=5, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=64, help="每批样本数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument("--device", default="auto", help="cpu 或 cuda，auto 为自动选择")
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"使用设备：{device}")

    train_loader, val_loader, test_loader = build_loaders(args.batch_size)

    # 模型、损失函数、优化器
    model = DigitCNN().to(device)
    print(f"模型参数量：{sum(p.numel() for p in model.parameters()):,}")
    criterion = nn.CrossEntropyLoss()  # 多分类标配：内部已包含 softmax
    optimizer = optim.Adam(model.parameters(), lr=args.lr)  # Adam 收敛快，适合小项目

    history = {"epoch": [], "train_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc, best_epoch = 0.0, 0
    start = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_acc = evaluate(model, val_loader, device)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 4))
        history["train_acc"].append(round(train_acc, 4))
        history["val_acc"].append(round(val_acc, 4))

        # 只保存验证集表现最好的那一轮，避免“最后一轮反而过拟合”
        flag = ""
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            torch.save(model.state_dict(), "mnist_cnn.pth")
            flag = "  ← 保存为当前最佳"

        print(f"第 {epoch} 轮 | 训练损失 {train_loss:.4f} | 训练准确率 {train_acc:.4%} "
              f"| 验证准确率 {val_acc:.4%} | 用时 {time.time() - t0:.1f}s{flag}")

    total_time = time.time() - start

    # 用保存下来的最佳权重在测试集上做最终评估
    model.load_state_dict(torch.load("mnist_cnn.pth", map_location=device))
    test_acc = evaluate(model, test_loader, device)

    print("\n" + "=" * 56)
    print(f"训练完成，共 {args.epochs} 轮，总用时 {total_time:.1f}s")
    print(f"最佳轮次：第 {best_epoch} 轮，验证准确率 {best_val_acc:.4%}")
    print(f"测试集准确率：{test_acc:.4%}（10000 张从未参与训练的图片）")
    print("=" * 56)

    history.update({
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "total_time_s": round(total_time, 1),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
    })
    with open("history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    print("训练日志已写入 history.json，模型已保存为 mnist_cnn.pth")


if __name__ == "__main__":
    main()