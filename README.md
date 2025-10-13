---
title: "💓 Heart AI — Deep Learning for ECG SHA Detection"
emoji: "🫀"
colorFrom: "red"
colorTo: "pink"
sdk: "gradio"
sdk_version: "3.50.2"
app_file: "app.py"
pinned: true
license: "mit"
python_version: "3.10"
---


# 💓 Heart AI — Deep Learning for ECG SHA Detection

An interactive **deep learning demo** that detects SHA patterns from ECG signals using a **ResNet1D multimodal neural network**.  
Built with **PyTorch**, **FastAI**, **Gradio**, and **SHAP** for model explainability and clinical interpretability.

---

## 🚀 Try It Out
1. Select a **patient index** using the input box or slider.  
2. Choose the number of **Top-N SHAP Leads** to highlight.  
3. Observe the **red-highlighted regions** that contribute most to the model’s prediction.  

🧠 The model integrates **ECG waveform data** and **patient metadata**  
(age, sex, height, weight) to predict whether a case is **SHA** or **Non-SHA**.  

---

## 🧩 Features
- 🔹 **ResNet1D backbone** for 1D signal analysis  
- 🔹 **Multimodal fusion** (signal + metadata)  
- 🔹 **SHAP-based explanations** for transparency  
- 🔹 **Interactive visualization** for all 12 ECG leads  
- 🔹 Deployed with **Gradio** for an intuitive web interface  

---

## 📊 Technical Overview
This model processes 12-lead ECG signals (shape: *12 × 5000*)  
and patient information (age, sex, height, weight) through a hybrid architecture:

- **Signal Encoder:** ResNet1D-18 backbone generating 128-D features  
- **Metadata Encoder:** 2-layer MLP producing 16-D features  
- **Fusion & Classifier:** Combined feature vector → SHA probability  
- **Explainability:** SHAP Gradient Explainer identifies the most influential time segments  

---

## 👨‍💻 Author
**Created by [Marwan Shamsan](https://huggingface.co/MarwanShamsan)**  
A portfolio showcase of applied deep learning, biomedical signal processing, and model interpretability.

---

## 🫀 Acknowledgments
Inspired by the PTB-XL dataset and the FastAI deep learning framework.  
Special thanks to the open-source community for enabling accessible AI research.

