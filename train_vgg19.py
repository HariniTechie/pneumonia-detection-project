import os
import tensorflow as tf
from tensorflow.keras.applications import VGG19
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

# -------------------------------
# 1. Dataset paths
# -------------------------------
train_dir = r"C:\Users\DELL\Downloads\archive\chest_xray\train"
test_dir = r"C:\Users\DELL\Downloads\archive\chest_xray\test"


# -------------------------------
# 2. Image parameters
# -------------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 5   # keep low (VGG is heavy)

# -------------------------------
# 3. Data preprocessing + augmentation
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    shear_range=0.2,
    horizontal_flip=True
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

test_generator = test_datagen.flow_from_directory(
    test_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary"
)

# -------------------------------
# 4. Load VGG-19 (pretrained)
# -------------------------------
base_model = VGG19(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)

# Freeze VGG-19 layers
for layer in base_model.layers:
    layer.trainable = False

# -------------------------------
# 5. Add custom classifier
# -------------------------------
x = base_model.output
x = Flatten()(x)
x = Dense(256, activation="relu")(x)
x = Dropout(0.5)(x)
output = Dense(1, activation="sigmoid")(x)

model = Model(inputs=base_model.input, outputs=output)

# -------------------------------
# 6. Compile model
# -------------------------------
model.compile(
    optimizer=Adam(learning_rate=0.0001),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# -------------------------------
# 7. Train model
# -------------------------------
history = model.fit(
    train_generator,
    validation_data=test_generator,
    epochs=EPOCHS
)

# -------------------------------
# 8. Save model
# -------------------------------
model.save("pneumonia_vgg19_model.h5")
print("✅ VGG-19 model saved as pneumonia_vgg19_model.h5")

# -------------------------------
# 9. Plot accuracy & loss
# -------------------------------
plt.figure(figsize=(12, 5))

# Accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history["accuracy"], label="Train Accuracy")
plt.plot(history.history["val_accuracy"], label="Val Accuracy")
plt.legend()
plt.title("VGG-19 Accuracy")

# Loss
plt.subplot(1, 2, 2)
plt.plot(history.history["loss"], label="Train Loss")
plt.plot(history.history["val_loss"], label="Val Loss")
plt.legend()
plt.title("VGG-19 Loss")

plt.savefig("vgg19_accuracy_loss.png")
plt.show()
