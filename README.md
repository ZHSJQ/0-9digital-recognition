# 手写数字识别（Handwritten Digit Recognition）

《人工智能导论》选题四实践项目：基于卷积神经网络 + Streamlit 交互画布的手写数字识别。

## 当前进展

- 训练脚本按 55000 / 5000 划分训练集与验证集，每轮评估，只保存验证集表现最好的权重
- 模型结构抽到 `model.py`，训练脚本 `mn.py` 和网页应用 `app.py` 共用同一份定义
- 训练与推理统一使用 MNIST 官方均值和标准差 `0.1307 / 0.3081` 做归一化
- 画布输入（500 张模拟样本）识别率：**87.80%**（仅修正归一化后）

## 文件说明

| 文件 | 作用 |
| --- | --- |
| `model.py` | CNN 结构定义，训练脚本和网页应用共用 |
| `mn.py` | 训练脚本：下载 MNIST、训练、每轮评估、保存验证集最优权重 |
| `app.py` | 网页应用：画布书写、预处理、预测与概率展示 |
| `mnist_cnn.pth` | 训练好的模型权重 |
| `history.json` | 每轮的损失与准确率 |

## 运行

```bash
pip install -r requirements.txt
python mn.py              # 训练模型，生成 mnist_cnn.pth 与 history.json
streamlit run app.py      # 启动网页应用，打开 http://localhost:8501
```
