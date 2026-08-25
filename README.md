# Brain Tumor  (Image segmentation)

Dự án này xây dựng mô hình học sâu để phát hiện và phân đoạn (segmentation) khối u não trên ảnh MRI (Magnetic Resonance Imaging).

---

## 1.chức năng
Khác với bài toán classification, mô hình không chỉ dự đoán có u hay không mà còn xác định chính xác vùng pixel chứa khối u, hỗ trợ:
- Hỗ trợ bác sĩ trong chẩn đoán hình ảnh
- Định vị kích thước và vị trí khối u
- Là bước tiền xử lý cho hệ thống Medical AI nâng cao

## 2. kết quả quá trình train
![Tensorboard result](reports/img.png)

---

## 3. Cấu trúc thư mục

```text
segmentation_brain_tumor
├── data
│   ├── preprocessed
│   │   ├── train
│   │   │   ├── images
│   │   │   └── masks
│   │   └── val
│   │       ├── images
│   │       └── masks
│   └── raw
│       └── archive
│           ├── images
│           └── masks
├── reports
├── src
├── tensorboard
└── trained_models
```
## 4 Dataset

### 4.1 Tải dữ liệu

- Kaggle (khuyên dùng):  
  https://www.kaggle.com/datasets/nikhilroxtomar/brain-tumor-segmentation

### 4.2 Cách dùng dữ liệu
1.Đặt vào thư mục:
```text
data/raw/
```

## 5. Cài đặt

### 5.1 Tạo môi trường ảo (khuyên dùng)

```bash
python -m venv venv
```

**Windows**
```bash
venv\Scripts\activate
```

**Linux / macOS**
```bash
source venv/bin/activate
```

---

### 5.2 Cài thư viện

```bash
pip install -r requirements.txt
```

## 6. chỉnh cấu hình tham số mặc định
```text
config.py
```

---

## 7 Train model **(BẮT BUỘC)**

### 7.1 chạy các lệnh sau

```bash
python -m src.train 
```

### 7.2 Model sau khi train sẽ nằm trong:
```text
trained_models/best_cnn.pt
trained_models/last_cnn.pt
```

---
## 8. chạy docker file
### 8.1 chạy docker image
```bash
docker build -t  braintumor .
```

### 8.2 chạy vào trong docker container 
```bash
docker run -it  --rm --gpus all -v ${PWD}/data/:/BrainTumor/data -v ${PWD}/trained_models:/BrainTumor/trained_models -v ${PWD}/tensorboard:/BrainTumor/tensorboard   braintumor bash
```
- sau khi vào trong chạy các lệnh train như phần 7

### 8.3 chạy luôn wed để có check point
```bash
docker run  --rm -p 5000:5000 -v ${PWD}/trained_models:/BrainTumor/trained_models  braintumor
```

## 9. xem quá trình train và triển khai test thử

1. xem quá trình train
```bash
tensorboard --logdir reports/tensorboard
```
2. test thử
```text
python -m src.local_test -p (đường dẫn ảnh)
``` 


## 10. Chạy ứng dụng wed, test

```bash
python app.py
```
Mặc định ứng dụng chạy tại:

http://127.0.0.1:5000

---

## 👤 Tác giả

Phan Tùng  
GitHub: https://github.com/phantung205

