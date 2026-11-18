# -*- coding: utf-8 -*-
"""
app.py —— 手写数字识别网页应用（Streamlit，v0.1）

启动方式：
    streamlit run app.py
浏览器会自动打开 http://localhost:8501，在画布上写 0~9，点 Predict 看结果。
"""

import numpy as np
import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
from streamlit_drawable_canvas import st_canvas

st.set_page_config(page_title="Handwritten Digit Recognition", layout="centered")
st.title("✍️ 手写数字识别（MNIST）")
st.write("在下面的画布上写一个 0~9 的数字，点击 **Predict**，模型会给出预测结果和概率分布。")


# 与 mn.py 里一字不差的一份定义（必须保持一致，否则加载权重要报错）
class DigitCNN(nn.Module):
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


@st.cache_resource
def load_model(path="./mnist_cnn.pth"):
    m = DigitCNN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


model = load_model()

canvas_result = st_canvas(
    fill_color="white",
    stroke_width=15,
    stroke_color="black",
    background_color="white",
    width=300,
    height=300,
    drawing_mode="freedraw",
    key="canvas",
)

to_tensor = transforms.Compose([
    transforms.Resize((28, 28)),             # 整张画布直接缩到 28×28
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,)),    # 按 0.5 归一化
])


def canvas_to_28(img_rgba):
    """把 300×300 的画布图变成为 28×28 的黑底白字灰度图。"""
    gray = img_rgba.convert("L")
    arr = 255 - np.array(gray)               # 白底黑字 → 黑底白字
    return Image.fromarray(arr).resize((28, 28), Image.LANCZOS)


if st.button("🔍 Predict", type="primary"):
    data = canvas_result.image_data
    if data is not None:
        img = Image.fromarray(np.asarray(data, dtype="uint8"))
        img28 = canvas_to_28(img)

        x = to_tensor(img28).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(model(x), dim=1).squeeze()
        pred = int(probs.argmax())

        left, right = st.columns([1, 1.4])
        with left:
            st.image(img, caption="你画的图", width=180)
            st.image(img28, caption="送进模型的 28×28", width=120)
        with right:
            st.markdown(f"## 识别结果：**{pred}**")
            st.caption(f"把握度：{probs[pred] * 100:.1f}%")
            st.bar_chart({str(i): float(probs[i]) for i in range(10)})
    else:
        st.warning("画布是空的，先写个数字吧。")
