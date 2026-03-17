import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.optimizers import Adam

# -------------------------------
# 1️⃣ Dataset paths
# -------------------------------
train_dir = r"C:\Users\DELL\Desktop\pneumonia_project\dataset\train"
val_dir   = r"C:\Users\DELL\Desktop\pneumonia_project\dataset\val"
test_dir  = r"C:\Users\DELL\Desktop\pneumonia_project\dataset\test"

# -------------------------------
# 2️⃣ Image preprocessing
# -------------------------------
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    width_shift_range=0.1,
    height_shift_range=0.1,
    shear_range=0.1,
    zoom_range=0.1,
    horizontal_flip=True,
    fill_mode='nearest'
)

val_datagen = ImageDataGenerator(rescale=1./255)

train_generator = train_datagen.flow_from_directory(
    train_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

val_generator = val_datagen.flow_from_directory(
    val_dir,
    target_size=(224, 224),
    batch_size=32,
    class_mode='binary'
)

# -------------------------------
# 3️⃣ Load ResNet-50 base model
# -------------------------------
base_model = tf.keras.applications.ResNet50(
    weights='imagenet', 
    include_top=False, 
    input_shape=(224, 224, 3)
)

# Freeze ALL layers first
for layer in base_model.layers:
    layer.trainable = False

# -------------------------------
# 4️⃣ Add custom classifier
# -------------------------------
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(512, activation='relu')(x)
x = Dropout(0.5)(x)
predictions = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=predictions)

# Compile initial model
model.compile(
    optimizer=Adam(learning_rate=1e-4),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# 6️⃣ Fine-tuning top layers
# -------------------------------
# Unfreeze last 50 layers for fine-tuning
for layer in base_model.layers[-50:]:
    layer.trainable = True

# Compile with lower learning rate for fine-tuning
model.compile(
    optimizer=Adam(learning_rate=1e-5),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# -------------------------------
# 7️⃣ Train fine-tuned model
# -------------------------------
history = model.fit(
    train_generator,
    validation_data=val_generator,
    epochs=10,       # You can increase to 20-30
    verbose=1
)

# -------------------------------
# 8️⃣ Save fine-tuned model
# -------------------------------
model.save("pneumonia_resnet50_finetuned.h5")
