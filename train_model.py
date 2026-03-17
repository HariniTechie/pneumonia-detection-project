import os
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator

# =============================
# PATHS (CHANGE ONLY IF NEEDED)
# =============================
train_dir = r"C:\Users\DELL\Downloads\archive\chest_xray\train"
val_dir   = r"C:\Users\DELL\Downloads\archive\chest_xray\val"
test_dir  = r"C:\Users\DELL\Downloads\archive\chest_xray\test"

# =============================
# IMAGE PARAMETERS
# =============================
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10

# =============================
# DATA GENERATORS
# =============================
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.2,
    horizontal_flip=True
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# =============================
# CNN MODEL
# =============================
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2,2),

    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

# =============================
# COMPILE MODEL
# =============================
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# =============================
# TRAIN MODEL
# =============================
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator
)

# =============================
# SAVE MODEL
# =============================
model.save("pneumonia_model.h5")
print("✅ Model saved as pneumonia_model.h5")

# =============================
# PLOTS
# =============================
# Accuracy
plt.figure()
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Val Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epochs')
plt.ylabel('Accuracy')
plt.legend()
plt.savefig("accuracy_plot.png")
plt.show()

# Loss
plt.figure()
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title('Model Loss')
plt.xlabel('Epochs')
plt.ylabel('Loss')
plt.legend()
plt.savefig("loss_plot.png")
plt.show()
