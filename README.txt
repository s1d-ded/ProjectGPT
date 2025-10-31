# 🌿 Plant Disease & Pest Classifier

A deep learning model built with TensorFlow that classifies images into:
- **Plant (healthy)**
- **Disease**
- **Pest**

---

## 🚀 How to Run

1. **Clone this repository**
   ```bash
   git clone https://github.com/<your-username>/ProjectGPT.git
   cd ProjectGPT
   ```

2. **Set up environment (optional but recommended)**
   ```bash
   python -m venv venv
   venv\Scripts\activate   # (on Windows)
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the predictor**
   ```bash
   python predict_user_input.py
   ```

5. **Enter image path**
   Example:
   ```
   C:\Users\<YourName>\Downloads\test3.webp
   ```

---

## 🧠 Model Info
- Framework: TensorFlow / Keras  
- Input: Plant image (any format like JPG, PNG, WEBP)  
- Output: One of three classes — `plant`, `disease`, `pest`

---

## 📂 Files
| File | Description |
|------|--------------|
| `predict_user_input.py` | Script to load model and classify images |
| `plant_classifier_model.h5` | Pre-trained model |
| `requirements.txt` | Required libraries |
| `sample_images/` | Example input images |

---

## 🏆 Hackathon Notes
- This project is designed for easy deployment and testing.
- Model is pre-trained — no dataset or retraining needed to run.
