# YOLOv7 Bone Fracture Detection Deployment with streamlit

## Tarayıcıdan tek tuşla analiz (Chrome eklentisi + API)

PACS gibi tarayıcıda açılan görüntüleri tek tuşla analiz etmek için:

- `api/`: Aynı modeli kullanan FastAPI servisi (`POST /predict`, `GET /health`).
  Yerelde: `pip install -r requirements-api.txt torch torchvision` ve
  `uvicorn api.main:app --port 7860`.
- `Dockerfile`: API'yi Google Cloud Run'da ya da hastane içi bir sunucuda çalıştırır.
- `deploy/gcp/setup.sh`: Google Cloud'u tek seferde hazırlar (Cloud Shell'de çalıştırılır):
  API'leri açar, imaj deposunu ve deploy servis hesabını oluşturur, GitHub'a eklenecek
  değerleri yazdırır.
- `.github/workflows/deploy-cloud-run.yml`: `GCP_SA_KEY` secret'ı ve `GCP_PROJECT_ID`
  değişkeni tanımlanınca imajı derleyip Cloud Run'a yükler; API adresini çalışma özetine
  yazar. `BONESCAN_API_KEY` secret'ı API anahtarı olarak servise aktarılır.
- `extension/`: Chrome eklentisi. Kurulum için `extension/README.md`.

Streamlit uygulaması (`app.py`) bu eklemelerden etkilenmez.


## Model karşılaştırması (FracAtlas)

`tools/benchmark_models.py`, mevcut YOLOv7'yi ultralytics tabanlı aday modellerle
aynı grafilerde karşılaştırır (duyarlılık, özgüllük, konum isabeti, AUC, CPU süresi).
Uygulamaya dokunmaz.

```bash
pip install ultralytics   # yalnızca aday modeller için
# FracAtlas: https://doi.org/10.6084/m9.figshare.22363012 (CC BY 4.0) indirip açın
python tools/benchmark_models.py --fracatlas ~/FracAtlas \
    --model yolov7=weights/best.pt \
    --model ju_yolov8=ultralytics:ju_yolov8_best.pt \
    --limit 400
```

**YOLO11s (FracAtlas) ile karşılaştırma.** Bu model FracAtlas'la eğitildi; adil
olması için yalnızca yazarın sabit bölmesindeki 614 test grafisi kullanılır
(`--split test`, varsayılan). ONNX dosyasını Hugging Face'ten indirin:
https://huggingface.co/MHkhan50/fracatlas-convnext-tiny/blob/main/yolo11s_fracatlas.onnx

```bash
python tools/benchmark_models.py --fracatlas ~/FracAtlas \
    --model yolov7=weights/best.pt \
    --model yolo11s=ultralytics:yolo11s_fracatlas.onnx
```

RuiyangJu YOLOv8 ağırlığı:
https://github.com/RuiyangJu/Bone_Fracture_Detection_YOLOv8/releases/download/Trained_model/best.pt
Sonuçlar `benchmark_out/rapor.md` dosyasına yazılır.

### TypeSafe Jev ile deneme (isteğe bağlı)

Jev 1.14'ün görüntü ve kutu (Box) özellikleri deneysel. TypeSafe bunları henüz
üretime hazır saymıyor. Grafiler TypeSafe sunucularına gönderilir, bu yüzden ad
veya kimlik bilgisi içermemelidir.

```bash
export TYPESAFE_API_KEY=...                       # https://console.typesafe.ai/
python tools/try_jev.py test_images/fracture_elbow.jpg      # tek grafi
python tools/benchmark_models.py --fracatlas ~/FracAtlas --limit 100 \
    --model yolov7=weights/best.pt --model jev=jev:jev-1.14.0   # karşılaştırma
```
