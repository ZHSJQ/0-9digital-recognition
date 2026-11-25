# -*- coding: utf-8 -*-
"""
app.py —— 手写数字识别网页应用（Streamlit，v0.2）

启动方式：
    streamlit run app.py
浏览器会自动打开 http://localhost:8501，在画布上写 0~9，点 Predict 看结果。

v0.2 改动：
    1. 模型结构改为从 model.py 导入，不再和训练脚本各写一份
    2. 归一化参数改为 MNIST 官方的 0.1307 / 0.3081，与训练时一致
"""

import numpy as np
import streamlit as st
import torch
import torchvision.transforms as transforms
from PIL import Image
from streamlit_drawable_canvas import st_canvas

from model import DigitCNN  # 与训练脚本共用同一份结构

st.set_page_config(page_title="Handwritten Digit Recognition", layout="centered")
st.title("✍️ 手写数字识别（MNIST）")
st.write("在下面的画布上写一个 0~9 的数字，点击 **Predict**，模型会给出预测结果和概率分布。")

# 归一化参数必须和 mn.py 训练时保持完全一致
MNIST_MEAN, MNIST_STD = (0.1307,), (0.3081,)


@st.cache_resource
def load_model(path="./mnist_cnn.pth"):
    m = DigitCNN()
    m.load_state_dict(torch.load(path, map_location="cpu"))
    m.eval()
    return m


model = load_model()

if "canvas_id" not in st.session_state:
    st.session_state.canvas_id = 0

canvas_result = st_canvas(
    fill_color="white",
    stroke_width=15,
    stroke_color="black",
    background_color="white",
    width=300,
    height=300,
    drawing_mode="freedraw",
    key=f"canvas_{st.session_state.canvas_id}",
)

if st.button("🧹 清空画布"):
    st.session_state.canvas_id += 1
    st.rerun()


def canvas_to_28(img_rgba):
    """把 300×300 的画布图变成 28×28 的黑底白字灰度图。"""
    gray = img_rgba.convert("L")
    arr = 255 - np.array(gray)
    return Image.fromarray(arr).resize((28, 28), Image.LANCZOS)


to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(MNIST_MEAN, MNIST_STD),
])


def predict(img_rgba):
    img28 = canvas_to_28(img_rgba)
    x = to_tensor(img28).unsqueeze(0)
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1).squeeze()
    return int(probs.argmax()), probs.numpy(), img28


if st.button("🔍 Predict", type="primary"):
    data = canvas_result.image_data
    if data is not None:
        img = Image.fromarray(np.asarray(data, dtype="uint8"))
        pred, probs, img28 = predict(img)

        left, right = st.columns([1, 1.4])
        with left:
            st.image(img, caption="你画的图", width=180)
            st.image(img28, caption="送进模型的 28×28", width=120, clamp=True)
        with right:
            st.markdown(f"## 识别结果：**{pred}**")
            st.caption(f"把握度：{probs[pred] * 100:.1f}%")
            st.bar_chart({str(i): float(probs[i]) for i in range(10)})
    else:
        st.warning("画布是空的，先写个数字吧。")
