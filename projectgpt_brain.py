# 🧠 ProjectGPT - Model Creation (Structure Only)
# By Sid & GP

import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.utils import plot_model

# --- 1️⃣ Create the model structure ---
model = models.Sequential([
    layers.Input(shape=(180, 180, 3)),        # Input layer (image size 180x180)
    layers.Rescaling(1./255),                 # Normalize pixel values
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, (3, 3), activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(3, activation='softmax')     # Output layer (Plant, Pest, Disease)
])

# --- 2️⃣ Compile (prepare for training later) ---
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

# --- 3️⃣ Print model summary ---
print("\n🧠 ProjectGPT Model Summary:\n")
model.summary()

# --- 4️⃣ Save the model (empty brain) ---
model.save("projectgpt_brain.h5")
print("\n✅ Model structure created and saved as 'projectgpt_brain.h5'\n")

# --- 5️⃣ Optional: Visualize model structure ---
try:
    plot_model(model, to_file='projectgpt_structure.png', show_shapes=True, show_layer_names=True)
    print("📊 Model structure diagram saved as 'projectgpt_structure.png'")
except Exception as e:
    print("⚠️ Could not generate structure image:", e)
