# Cài Kaggle API
!pip install -q kaggle
# Tạo thư mục kaggle
import os
os.environ['KAGGLE_CONFIG_DIR'] = "/content"
from google.colab import files
files.upload()  # chọn kaggle.json từ máy
# Tải dataset Flowers Recognition (public)
!kaggle datasets download -d alxmamaev/flowers-recognition -p /content/dataset
# Giải nén
import zipfile
with zipfile.ZipFile("/content/dataset/flowers-recognition.zip","r") as zip_ref:
    zip_ref.extractall("/content/dataset")
# Kiểm tra thư mục
!ls /content/dataset/flowers
from tensorflow.keras.preprocessing.image import ImageDataGenerator
IMG_SIZE = (150, 150)
BATCH_SIZE = 32
train_dir = "/content/dataset/flowers"
# Augmentation + train/validation split
datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True
)
train_gen = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training'
)
val_gen = datagen.flow_from_directory(
    train_dir,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation'
)
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
model = Sequential([
    Conv2D(32, (3,3), activation='relu', input_shape=(150,150,3)),
    MaxPooling2D(2,2),
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),
    Flatten(),
    Dense(128, activation='relu'),
    Dropout(0.5),
    Dense(5, activation='softmax')  # 5 loại hoa
])
model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
model.summary()
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15
)
history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=15
)
