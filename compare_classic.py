# -*- coding: utf-8 -*-
"""
compare_classic.py —— 经典机器学习算法 vs 卷积神经网络

题目要求做“经典机器学习算法实践”，所以除了 CNN，还要用 scikit-learn 里的
KNN、支持向量机、随机森林、逻辑回归在同一批数据上跑一遍，做个横向对比。
所有算法都用完全相同的训练集和测试集，保证对比公平。

为了控制 CPU 上的耗时，经典算法使用 10000 张训练 / 2000 张测试的子集；
CNN 也在同一子集上重新训练一次，这样大家站在同一起跑线上。

用法：
    python compare_classic.py
输出：
    控制台对比表 + figs/compare_models.png + classic_result.json
"""

import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

from model import DigitCNN

MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)
N_TRAIN, N_TEST = 10000, 2000


def load_numpy_data():
    """把 MNIST 读成 numpy 数组：经典算法要的是“摊平的像素向量”。"""
    tf = transforms.Compose([transforms.ToTensor()])
    tr = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    te = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=tf)

    rng = np.random.default_rng(0)  # 固定种子，保证每次抽到的子集相同
    tr_idx = rng.choice(len(tr), N_TRAIN, replace=False)
    te_idx = rng.choice(len(te), N_TEST, replace=False)

    # torch tensor → numpy 并摊平：1×28×28 → 784 维向量，取值 0~1
    X_train = tr.data[tr_idx].numpy().reshape(N_TRAIN, -1).astype(np.float32) / 255.0
    y_train = tr.targets[tr_idx].numpy()
    X_test = te.data[te_idx].numpy().reshape(N_TEST, -1).astype(np.float32) / 255.0
    y_test = te.targets[te_idx].numpy()
    return X_train, y_train, X_test, y_test, tr, tr_idx, te, te_idx


def run_cnn_on_subset(tr, tr_idx, te, te_idx, epochs=5):
    """在同一子集上训练一个小 CNN，作为深度学习的代表。"""
    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    tr_norm = torchvision.datasets.MNIST(root="./data", train=True, download=True, transform=tf)
    te_norm = torchvision.datasets.MNIST(root="./data", train=False, download=True, transform=tf)

    train_sub = torch.utils.data.Subset(tr_norm, tr_idx)
    test_sub = torch.utils.data.Subset(te_norm, te_idx)
    train_loader = torch.utils.data.DataLoader(train_sub, batch_size=64, shuffle=True)
    test_loader = torch.utils.data.DataLoader(test_sub, batch_size=512, shuffle=False)

    model = DigitCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)

    t0 = time.time()
    for epoch in range(epochs):
        model.train()
        for images, labels in train_loader:
            loss = criterion(model(images), labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    train_time = time.time() - t0

    model.eval()
    t0 = time.time()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in test_loader:
            correct += (model(images).argmax(1) == labels).sum().item()
            total += images.size(0)
    predict_time = time.time() - t0
    return correct / total, train_time, predict_time


def main():
    X_train, y_train, X_test, y_test, tr, tr_idx, te, te_idx = load_numpy_data()
    print(f"训练集 {X_train.shape[0]} 张（每张 {X_train.shape[1]} 维），测试集 {X_test.shape[0]} 张\n")

    # 四个经典算法：从“只会比距离”到“会找最大间隔”，再到“一堆决策树投票”
    models = [
        ("KNN (k=3)", KNeighborsClassifier(n_neighbors=3)),
        ("逻辑回归", LogisticRegression(max_iter=1000)),
        ("随机森林 (100 棵)", RandomForestClassifier(n_estimators=100, n_jobs=2, random_state=0)),
        ("SVM (RBF 核)", SVC(kernel="rbf", C=10, gamma="scale")),
    ]

    results = []
    for name, clf in models:
        t0 = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        pred = clf.predict(X_test)
        predict_time = time.time() - t0

        acc = accuracy_score(y_test, pred)
        results.append({"name": name, "accuracy": round(float(acc), 4),
                        "train_time": round(train_time, 2),
                        "predict_time": round(predict_time, 2)})
        print(f"{name:<18} 准确率 {acc:.2%} | 训练 {train_time:6.1f}s | 预测 {predict_time:5.1f}s")

    # 同一子集上的 CNN
    print("\n正在同一子集上训练 CNN（5 轮）...")
    acc, t_train, t_pred = run_cnn_on_subset(tr, tr_idx, te, te_idx)
    results.append({"name": "CNN（本项目）", "accuracy": round(float(acc), 4),
                    "train_time": round(t_train, 2), "predict_time": round(t_pred, 2)})
    print(f"{'CNN（本项目）':<18} 准确率 {acc:.2%} | 训练 {t_train:6.1f}s | 预测 {t_pred:5.1f}s")

    # ---------- 画对比图 ----------
    fig, ax = plt.subplots(figsize=(7.6, 3.8))
    names = [r["name"] for r in results]
    accs = [r["accuracy"] * 100 for r in results]
    colors = ["#9aa7b8"] * (len(results) - 1) + ["#2b6cb0"]
    bars = ax.barh(names, accs, color=colors)
    for b, a in zip(bars, accs):
        ax.text(a + 0.3, b.get_y() + b.get_height() / 2, f"{a:.2f}%", va="center", fontsize=9)
    ax.set_xlim(80, 101)
    ax.set_xlabel("同一批 2000 张测试图上的准确率（%）")
    ax.set_title("经典机器学习算法与 CNN 的对比（同为 10000 张训练图）")
    ax.invert_yaxis()
    fig.tight_layout()
    fig.savefig("figs/compare_models.png", dpi=200)
    plt.close(fig)

    with open("classic_result.json", "w", encoding="utf-8") as f:
        json.dump({"n_train": N_TRAIN, "n_test": N_TEST, "results": results},
                  f, ensure_ascii=False, indent=2)
    print("\n结果已写入 classic_result.json，对比图存到 figs/compare_models.png")


if __name__ == "__main__":
    main()