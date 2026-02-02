import os
import shutil
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization, Input
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, ReduceLROnPlateau

# --- 1. KONFIGURASI PATH YANG ROBUST ---
# Mengambil lokasi absolut file train.py ini berada
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
# Asumsi folder 'data' ada di dalam folder 'ml' (sebelah train.py)
BASE_DIR = os.path.join(SCRIPT_DIR, 'data') 

TRAIN_DIR = os.path.join(BASE_DIR, 'train')
TEST_DIR = os.path.join(BASE_DIR, 'test')
IMG_SIZE = 48
BATCH_SIZE = 64
EPOCHS = 40
CLASSES = ['angry', 'happy', 'neutral', 'sad', 'stress']

print(f"📂 Mencari dataset di: {BASE_DIR}")

# Cek apakah folder data ada
if not os.path.exists(TRAIN_DIR):
    print(f"❌ ERROR: Folder tidak ditemukan: {TRAIN_DIR}")
    print("   Pastikan kamu sudah extract dataset FER2013 ke folder 'ml/data'")
    print("   Struktur harus: ngemood/ml/data/train/angry ...")
    exit()

# --- 2. DATASET PREPARATION (MAPPING KELAS) ---
def reorganize_folders(root_path):
    """Menggabungkan fear, disgust, surprise menjadi 'stress'"""
    stress_path = os.path.join(root_path, 'stress')
    os.makedirs(stress_path, exist_ok=True)
    
    # Kelas yang akan digabung
    merge_classes = ['fear', 'surprise', 'disgust']
    
    moved_count = 0
    for cls in merge_classes:
        cls_path = os.path.join(root_path, cls)
        if os.path.exists(cls_path):
            files = os.listdir(cls_path)
            for filename in files:
                src = os.path.join(cls_path, filename)
                dst = os.path.join(stress_path, f"{cls}_{filename}")
                if not os.path.exists(dst): # Hindari overwrite jika sudah ada
                    shutil.move(src, dst)
                    moved_count += 1
            # Hapus folder lama jika kosong
            if not os.listdir(cls_path):
                os.rmdir(cls_path)
    
    if moved_count > 0:
        print(f"   ✅ Berhasil memindahkan {moved_count} gambar ke folder 'stress' di {root_path}")

print("🔄 Mengecek struktur folder...")
reorganize_folders(TRAIN_DIR)
reorganize_folders(TEST_DIR)

# --- 3. DATA GENERATORS ---
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=15,
    zoom_range=0.15,
    horizontal_flip=True,
    fill_mode='nearest'
)

test_datagen = ImageDataGenerator(rescale=1./255)

print("🔄 Memuat Data Training...")
train_gen = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='categorical',
    classes=CLASSES,
    shuffle=True
)

print("🔄 Memuat Data Validation...")
test_gen = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    color_mode='grayscale',
    class_mode='categorical',
    classes=CLASSES,
    shuffle=False
)

# Cek Safety agar tidak error division by zero
if train_gen.samples == 0:
    print("❌ ERROR: Tidak ada gambar ditemukan di folder train!")
    print(f"   Pastikan nama folder sesuai: {CLASSES}")
    exit()

# --- 4. BUILD CUSTOM CNN MODEL (Updated for Keras 3) ---
model = Sequential([
    Input(shape=(IMG_SIZE, IMG_SIZE, 1)), # Fix untuk warning input_shape
    
    # Block 1
    Conv2D(64, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(64, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.2),

    # Block 2
    Conv2D(128, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    Conv2D(128, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.2),

    # Block 3
    Conv2D(256, (3,3), padding='same', activation='relu'),
    BatchNormalization(),
    MaxPooling2D(pool_size=(2,2)),
    Dropout(0.2),
    
    # Dense Layers
    Flatten(),
    Dense(512, activation='relu'),
    BatchNormalization(),
    Dropout(0.5),
    Dense(len(CLASSES), activation='softmax')
])

model.compile(optimizer=Adam(learning_rate=0.001), 
              loss='categorical_crossentropy', 
              metrics=['accuracy'])

# --- 5. TRAINING ---
# Simpan model di folder parent (backend) agar mudah diakses nanti, atau di folder ini
MODEL_PATH = os.path.join(os.path.dirname(SCRIPT_DIR), 'backend', 'fer_model.h5')
# Jika folder backend belum ada, simpan di folder ml saja
if not os.path.exists(os.path.dirname(MODEL_PATH)):
    MODEL_PATH = 'fer_model.h5'

print(f"🚀 Mulai Training... Model akan disimpan di: {MODEL_PATH}")

checkpoint = ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.2, patience=3, min_lr=0.00001, verbose=1)

history = model.fit(
    train_gen,
    steps_per_epoch=train_gen.samples // BATCH_SIZE,
    epochs=EPOCHS,
    validation_data=test_gen,
    validation_steps=test_gen.samples // BATCH_SIZE,
    callbacks=[checkpoint, reduce_lr]
)

print("✅ Training selesai.")