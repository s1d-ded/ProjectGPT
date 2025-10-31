import os
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing import image_dataset_from_directory

# -------------------------------
# 1️⃣ TensorFlow-based image cleaner
# -------------------------------
def deep_tf_image_check(root_dir):
    print("🧹 Checking for corrupt images (TensorFlow decoder)...")
    removed = 0
    checked = 0

    for root, _, files in os.walk(root_dir):
        for file in files:
            if not file.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue
            file_path = os.path.join(root, file)
            checked += 1
            try:
                img_bytes = tf.io.read_file(file_path)
                tf.image.decode_image(img_bytes, channels=3)
            except Exception as e:
                os.remove(file_path)
                removed += 1
                print(f"⚠️ Removed corrupt image: {file_path} ({type(e).__name__})")
            
            if checked % 1000 == 0:
                print(f"→ Checked {checked} images...")

    print(f"\n✅ Finished checking {checked} images. Removed {removed} corrupt files.\n")


# -------------------------------
# 2️⃣ Dataset setup
# -------------------------------
dataset_dir = "dataset"
deep_tf_image_check(dataset_dir)

print("📦 Loading dataset from:", dataset_dir)

img_size = (180, 180)
batch_size = 32
train_ds = image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="training",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)
val_ds = image_dataset_from_directory(
    dataset_dir,
    validation_split=0.2,
    subset="validation",
    seed=123,
    image_size=img_size,
    batch_size=batch_size
)

class_names = train_ds.class_names
print("✅ Classes found:", class_names)

# -------------------------------
# 3️⃣ Model creation
# -------------------------------
print("\n🏗️ Building model...")
model = models.Sequential([
    layers.Rescaling(1./255, input_shape=(180, 180, 3)),
    layers.Conv2D(32, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(64, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Conv2D(128, 3, activation='relu'),
    layers.MaxPooling2D(),
    layers.Flatten(),
    layers.Dense(128, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)
print("✅ Model built successfully.\n")

# -------------------------------
# 4️⃣ Train safely
# -------------------------------
AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_ds = val_ds.cache().prefetch(buffer_size=AUTOTUNE)

print("🚀 Starting training...\n")
try:
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=10
    )
    model.save("plant_classifier_model.h5")
    print("\n🎉 Training complete! Model saved as plant_classifier_model.h5")
except Exception as e:
    print("\n❌ TensorFlow encountered an image error during training.")
    print("💡 Try running this script again — it will automatically remove any problematic files.")
    print(f"Error details: {type(e).__name__}: {e}")
model.save("plant_disease_model.h5")
