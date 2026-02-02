# NgeMood - Machine Learning Pipeline 🤖

Folder ini berisi skrip dan sumber daya untuk melatih model **Facial Expression Recognition (FER)**  
yang digunakan oleh **Backend NgeMood**.

Pipeline ini berfokus pada **klasifikasi emosi wajah** berbasis citra grayscale dan  
dioptimalkan untuk kebutuhan inferensi real-time pada backend API.

---

## 📂 Struktur Folder

Pastikan struktur folder dataset Anda **sesuai** sebelum menjalankan proses training:

```
ml/
├── data/                   # Dataset (FER2013)
│   ├── train/              # Data pelatihan
│   │   ├── angry/
│   │   ├── happy/
│   │   ├── sad/
│   │   ├── neutral/
│   │   └── stress/
│   └── test/               # Data validasi
│       ├── angry/
│       ├── happy/
│       ├── sad/
│       ├── neutral/
│       └── stress/
├── train.py                # Script utama training model
└── README.md               # Dokumentasi ML Pipeline
```

---

## 🧠 Arsitektur Model

Model yang digunakan adalah **Custom Convolutional Neural Network (CNN)**  
dengan karakteristik:

- Input: **Grayscale Image 48×48**
- Lightweight & efisien untuk deployment backend
- Cocok untuk inference cepat pada FastAPI

### 🎭 Kelas Emosi (5 Kategori)

- **Angry** — Marah  
- **Happy** — Senang  
- **Sad** — Sedih  
- **Neutral** — Netral  
- **Stress** — Gabungan dari:
  - Fear
  - Disgust
  - Surprise  

> Penggabungan ini dilakukan untuk **menyederhanakan klasifikasi**  
> dan meningkatkan stabilitas prediksi emosi stress.

---

## 🛠️ Cara Melatih Model

### 1️⃣ Persiapkan Dataset

- Download dataset **FER2013** (misalnya dari Kaggle)
- Ekstrak dataset ke dalam folder:

```
ml/data/
```

Pastikan format folder sesuai dengan struktur di atas.

---

### 2️⃣ Install Dependencies

Pastikan Python environment Anda telah menginstall dependency berikut:

```bash
pip install tensorflow opencv-python matplotlib
```

---

### 3️⃣ Jalankan Training

Script `train.py` akan secara otomatis:

- Melakukan penyesuaian label (stress class)
- Data augmentation
- Training model CNN
- Menyimpan model hasil training

Jalankan perintah berikut:

```bash
python train.py
```

---

## 📦 Output Model

Setelah training selesai (± **40 epoch**):

- File model akan dihasilkan dengan nama:

```
fer_model.h5
```

### ⚠️ PENTING

Salin file model hasil training ke folder backend:

```
../backend/fer_model.h5
```

Tanpa file ini, **API Face Check-in tidak dapat melakukan inferensi emosi wajah**.

---

✨ **NgeMood ML Pipeline**  
Fondasi kecerdasan emosional aplikasi — dari data, ke model, hingga empati berbasis AI.
