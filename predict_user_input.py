from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import tensorflow as tf
import numpy as np
import os

# -------------------------------
# 1️⃣ Load the trained model
# -------------------------------
model_path = "plant_classifier_model.h5"
if not os.path.exists(model_path):
    print("❌ Model file not found! Make sure 'plant_classifier_model.h5' is in this folder.")
    exit()

print("✅ Model loaded successfully!")
model = load_model(model_path)

# -------------------------------
# 2️⃣ Auto-detect class names from dataset folder
# -------------------------------
dataset_dir = "dataset"

if not os.path.exists(dataset_dir):
    print("❌ Dataset folder not found! Make sure 'dataset' is in this folder.")
    exit()

# Get class names directly from the dataset structure
train_ds = tf.keras.utils.image_dataset_from_directory(
    dataset_dir,
    image_size=(180, 180),
    batch_size=1
)
class_names = train_ds.class_names
print("🌿 Classes detected:", class_names)

# -------------------------------
# 3️⃣ Take user input for prediction
# -------------------------------
img_path = input("\n🖼️ Enter image path (e.g., test.jpg): ").strip()

if not os.path.exists(img_path):
    print(f"❌ File not found: {img_path}")
    exit()

# Load and preprocess the image
img = image.load_img(img_path, target_size=(180, 180))
x = image.img_to_array(img)
x = np.expand_dims(x, axis=0)
x = x / 255.0

# -------------------------------
# 4️⃣ Predict
# -------------------------------
predictions = model.predict(x)
predicted_class = class_names[np.argmax(predictions)]
confidence = np.max(predictions) * 100

print("\n🌱 Prediction Result:")
print("----------------------")
print(f"✅ The model predicts: **{predicted_class}** ({confidence:.2f}% confidence)")
