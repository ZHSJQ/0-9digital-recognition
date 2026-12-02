# 手写数字识别（Handwritten Digit Recognition）

基于 PyTorch 卷积神经网络 + Streamlit 交互画布的手写数字识别系统。
《人工智能导论》选题四：经典机器学习算法实践（进阶档）。

## 当前进展（v0.3.0）

- MNIST 测试集（10000 张）：**98.98%**
- 模拟真人画布输入（500 张）：**92.60%**
- 画布预处理已改为「裁剪笔迹 → 等比缩放到 20×20 → 居中到 28×28」，并统一归一化参数

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `model.py` | CNN 结构定义，训练脚本和网页应用共用。`python model.py` 可打印结构与参数量 |
| `mn.py` | 训练脚本：下载 MNIST、训练、每轮评估、保存验证集最优权重 |
| `app.py` | 网页应用：画布书写、五步预处理、预测与概率展示 |
| `mnist_cnn.pth` | 训练好的模型权重 |
| `history.json` | 每轮的损失与准确率 |

## 安装

```bash
pip install -r requirements.txt
```

如果只想训练和评估、不用网页，可以只装 CPU 版 PyTorch（体积小很多）：

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

## 运行

**1. 训练模型**（首次运行会自动下载 MNIST 到 `./data`，约 11MB）

```bash
python mn.py                # 默认 5 轮
python mn.py --epochs 8 --lr 0.0005
```

CPU 上约 14 秒/轮，5 轮大约 70 秒。训练结束后会生成 `mnist_cnn.pth` 和 `history.json`。

**2. 启动网页应用**

```bash
streamlit run app.py
```

浏览器打开 http://localhost:8501 ，在画布上写 0~9，点 Predict。

## 预处理为什么这么麻烦

原版只做了「整图缩放到 28×28 + 反色」，实测只有 82.60%。问题有两个：

1. **归一化参数和训练时不一致**（训练用 ToTensor，推理用 Normalize(0.5)）→ 修好后 87.80%
2. **整图缩放让笔画过细**（300×300 里数字只占中间一块）→ 改成「裁剪笔迹 → 等比缩放到 20×20 → 居中到 28×28」后 92.60%

`app.py` 里的 `canvas_to_28()` 就是最终版本。

## 已知局限

- 只支持单个数字，不支持一张图里多个字符
- 不做拒识：画任何图形都会给出 0~9 的答案（界面会用「前二名差距」提示模型在犹豫）
- 对连笔、超小字、写到边角的输入效果明显下降（训练数据没有覆盖这类情况）
