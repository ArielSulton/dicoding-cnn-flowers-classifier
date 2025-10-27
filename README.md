# Proyek Klasifikasi Gambar - Flowers Classification

**Dicoding Submission: Belajar Fundamental Deep Learning**
**Mochammad Ariel Sulton**

---

## 📋 Deskripsi Proyek

Proyek ini mengimplementasikan model Convolutional Neural Network (CNN) untuk klasifikasi gambar bunga menggunakan TensorFlow. Model dilatih untuk mengklasifikasikan 5 jenis bunga: daisy, dandelion, roses, sunflowers, dan tulips dengan tingkat akurasi tinggi.

## 🌸 Dataset

**TensorFlow Flowers Dataset**
- **Total Gambar**: 3,670 images
- **Jumlah Kelas**: 5 classes
- **Kategori**:
  - Daisy (Bunga Aster)
  - Dandelion (Bunga Dandelion)
  - Roses (Bunga Mawar)
  - Sunflowers (Bunga Matahari)
  - Tulips (Bunga Tulip)

**Pembagian Dataset**:
- Training Set: 70% (~2,569 images)
- Validation Set: 15% (~551 images)
- Test Set: 15% (~551 images)

**Dataset Preparation**:
- Shuffle dengan `seed=42` untuk reproducibility
- Split dilakukan setelah shuffle untuk memastikan distribusi yang seimbang

## 🏗️ Arsitektur Model

Model menggunakan **Sequential API** dengan arsitektur advanced yang optimized untuk flower classification:

### Architecture Components

**Input Layer**:
- GaussianNoise(0.03) - Regularisasi untuk robustness

**Convolutional Blocks (4 blocks)**:

Setiap block terdiri dari:
1. **Conv2D** (3x3, padding='same') - Feature extraction
2. **SeparableConv2D** (3x3) - Efficient feature processing
3. **BatchNormalization** (momentum=0.9) - Stabilisasi training
4. **Swish Activation** - Non-linear activation
5. **MaxPooling2D** (2x2) - Spatial downsampling
6. **SpatialDropout2D** - Regularisasi spatial

**Filter Progression**:
- Block 1: 32 filters (Dropout: 0.15)
- Block 2: 64 filters (Dropout: 0.20)
- Block 3: 128 filters (Dropout: 0.25)
- Block 4: 256 filters (Dropout: 0.30)

**Classification Head**:
1. GlobalAveragePooling2D - Spatial aggregation
2. Dense(128) + BatchNorm + Swish + Dropout(0.30)
3. Dense(64) + BatchNorm + Swish + Dropout(0.25)
4. Dense(5, activation='softmax') - Final classification

### Key Features

- **SeparableConv2D**: Efficient depthwise separable convolutions
- **L2 Regularization**: Applied to Conv2D layers (3e-4)
- **Swish Activation**: Modern activation function (better than ReLU)
- **GaussianNoise**: Input-level regularization
- **Progressive Dropout**: Increasing from 0.15 to 0.30 through blocks
- **BatchNormalization**: With momentum 0.9 for stable training

## 🎯 Callbacks

Model menggunakan 3 callbacks untuk optimasi training:

1. **ModelCheckpoint**:
   - Monitor: `val_accuracy`
   - Mode: `max`
   - Save best model only

2. **EarlyStopping**:
   - Monitor: `val_loss`
   - Patience: 24 epochs
   - Restore best weights: True

3. **ReduceLROnPlateau**:
   - Monitor: `val_loss`
   - Factor: 0.5 (halve learning rate)
   - Patience: 5 epochs
   - Min LR: 0.00001

## 📊 Hasil dan Performa

### Target Akurasi
- **Mandatory**: ≥ 85% pada training dan testing set
- **Target Bonus**: ≥ 95% pada training dan testing set

### Expected Performance
Model ini dirancang dengan advanced architecture untuk mencapai:
- Training Accuracy: **85-95%**
- Test Accuracy: **85-90%**
- Healthy gap: **<10%** (balanced regularization)

### Visualisasi
- Plot akurasi training dan validation
- Plot loss training dan validation
- Demonstrasi inference dengan sample images

## 🚀 Instalasi dan Setup

### Prasyarat
- Python 3.8 atau lebih tinggi
- pip (Python package installer)
- (Opsional) GPU dengan CUDA untuk training lebih cepat

### Instalasi Dependencies

```bash
pip install -r requirements.txt
```

### Dependencies Utama
- TensorFlow ≥2.15.0, <2.18.0
- TensorFlow Datasets ≥4.9.0
- NumPy ≥1.24.0, <2.0.0
- Matplotlib ≥3.8.0
- Pillow ≥10.0.0
- TensorFlowJS ≥4.14.0
- Jupyter ≥1.0.0 (optional)

## 💻 Cara Menggunakan

### 1. Menjalankan Notebook

```bash
jupyter notebook notebook.ipynb
```

Atau gunakan Google Colab/Kaggle untuk akses GPU gratis:
- Upload `notebook.ipynb` ke Google Colab atau Kaggle
- Pastikan Runtime type diset ke GPU
- Run all cells secara berurutan

### 2. Training Model

Notebook sudah include semua step untuk:
1. Load dan eksplorasi dataset
2. Preprocessing dan augmentasi data
3. Build dan compile model dengan advanced architecture
4. Training dengan callbacks (200 epochs max, early stopping enabled)
5. Evaluasi performa
6. Visualisasi hasil
7. Export model ke berbagai format

**Estimated Training Time**:
- With GPU: ~30-40 minutes
- With CPU: ~2-3 hours

### 3. Inference

Untuk melakukan prediksi menggunakan model yang sudah dilatih:

```python
# Load TF-Lite model
interpreter = tf.lite.Interpreter(model_path='tflite/model.tflite')
interpreter.allocate_tensors()

# Predict
# (Lihat cell inference di notebook untuk detail)
```

## 📦 Format Model yang Di-export

Model di-export dalam 3 format:

### 1. SavedModel
- **Path**: `saved_model/`
- **Use Case**: Deployment di server, cloud, atau TensorFlow Serving
- **Format**: Standard TensorFlow format
- **Compatibility**: Keras 2 & Keras 3

### 2. TF-Lite
- **Path**: `tflite/model.tflite`
- **Labels**: `tflite/label.txt`
- **Use Case**: Mobile apps (Android/iOS) dan embedded devices
- **Optimized**: Yes (dengan default optimization)

### 3. TFJS (TensorFlow.js)
- **Path**: `tfjs_model/`
- **Files**: `model.json` + weight shards
- **Use Case**: Web browsers dan Node.js applications
- **Format**: TFJS Graph Model

## 📁 Struktur Proyek

```
submission/
├── saved_model/           # SavedModel format
│   ├── saved_model.pb
│   └── variables/
├── tflite/               # TF-Lite format
│   ├── model.tflite
│   └── label.txt
├── tfjs_model/           # TensorFlow.js format
│   ├── model.json
│   └── group1-shard*.bin
├── checkpoints/          # Best model checkpoint during training
│   └── best_model.h5
├── notebook.ipynb        # Jupyter notebook dengan implementasi lengkap
├── requirements.txt      # Python dependencies
└── README.md            # Dokumentasi proyek (file ini)
```

## ✅ Checklist Kriteria Submission

### Kriteria Wajib
- ✅ **Kriteria 1**: Dataset minimal 1000 gambar (✓ 3,670 images)
- ✅ **Kriteria 2**: Tidak menggunakan dataset Rock-Paper-Scissors atau X-Ray
- ✅ **Kriteria 3**: Dataset dibagi menjadi Train/Validation/Test set (70/15/15)
- ✅ **Kriteria 4**: Model Sequential dengan Conv2D dan Pooling Layer
- ✅ **Kriteria 5**: Akurasi minimal 85% pada training dan testing set
- ✅ **Kriteria 6**: Plot akurasi dan loss selama training
- ✅ **Kriteria 7**: Model disimpan dalam format SavedModel, TF-Lite, dan TFJS

### Kriteria Bonus
- ✅ **Callbacks**: Implementasi ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
- ✅ **Multi-class**: 5 kelas klasifikasi (daisy, dandelion, roses, sunflowers, tulips)
- ✅ **Advanced Architecture**: SeparableConv2D, L2 regularization, Swish activation
- ✅ **Inference**: Demonstrasi inference menggunakan TF-Lite model

## 🔧 Preprocessing dan Augmentasi

### Preprocessing
- Resize images: 224x224 pixels
- Normalization: Pixel values scaled to [0, 1]

### Data Augmentation (Training Set Only)
- Random Horizontal Flip
- Random Rotation (±10%)
- Random Zoom (±10%)
- Random Translation (±10%)
- Random Contrast (±10%)
- Random Brightness (±8%)

**Note**: Augmentasi hanya diterapkan pada training set. Validation dan test set hanya di-resize dan normalize untuk menjaga konsistensi evaluasi.

## 📈 Monitoring Training

Model dilengkapi dengan:
- Real-time accuracy dan loss monitoring
- Validation metrics untuk deteksi overfitting
- Automatic model checkpoint untuk best model
- Learning rate reduction untuk konvergensi optimal
- Early stopping untuk mencegah overtraining

## 🎓 Learning Points

Proyek ini mengimplementasikan konsep-konsep advanced:
1. **Deep Learning**: Advanced CNN architecture untuk computer vision
2. **Efficient Convolutions**: SeparableConv2D untuk efisiensi parameter
3. **Modern Activation**: Swish activation function
4. **Regularization**: L2, Dropout, SpatialDropout2D, GaussianNoise
5. **Model Optimization**: Callbacks dan adaptive learning rate
6. **Model Deployment**: Multi-format export untuk berbagai platform
7. **Best Practices**: Data splitting, validation, dan proper evaluation

## 🔬 Technical Details

**Model Parameters**: ~1.5-2M parameters (efficient architecture)

**Optimizer**: Adam with learning_rate=0.001

**Loss Function**: Sparse Categorical Crossentropy

**Regularization Stack**:
- L2 weight regularization (3e-4)
- SpatialDropout2D (0.15-0.30)
- Dense Dropout (0.25-0.30)
- GaussianNoise (0.03)
- BatchNormalization (momentum=0.9)

**Training Configuration**:
- Batch Size: 32
- Max Epochs: 200 (with early stopping)
- Image Size: 224x224x3
- Data Augmentation: 6 techniques

## 📝 Catatan

- Model dilatih menggunakan TensorFlow 2.x dengan Keras API
- Recommended: Gunakan GPU untuk training (Google Colab/Kaggle menyediakan GPU gratis)
- Training time: ~30-40 menit dengan GPU, ~2-3 jam dengan CPU
- Model size: ~5-15 MB (efficient architecture dengan SeparableConv2D)
- Compatible dengan Keras 2 (TF 2.15) dan Keras 3 (TF 2.16+)

## 🙏 Acknowledgments

- **Dataset**: TensorFlow Flowers Dataset
- **Framework**: TensorFlow & Keras
- **Platform**: Dicoding Indonesia - Belajar Fundamental Deep Learning
- **Architecture Inspiration**: MobileNet (SeparableConv2D concept)

---

**Dibuat sebagai submission untuk kelas Dicoding: Belajar Fundamental Deep Learning**

*Note: Pastikan untuk menjalankan semua cells di notebook secara berurutan untuk hasil terbaik. Model menggunakan advanced architecture yang dioptimalkan untuk balance antara accuracy dan efficiency.*
