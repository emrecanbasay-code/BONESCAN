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

