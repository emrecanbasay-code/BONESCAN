# YOLOv7 Bone Fracture Detection Deployment with streamlit

## Tarayıcıdan tek tuşla analiz (Chrome eklentisi + API)

PACS gibi tarayıcıda açılan görüntüleri tek tuşla analiz etmek için:

- `api/`: Aynı modeli kullanan FastAPI servisi (`POST /predict`, `GET /health`).
  Yerelde: `pip install -r requirements-api.txt torch torchvision` ve
  `uvicorn api.main:app --port 7860`.
- `Dockerfile`: API'yi Hugging Face Spaces (Docker) ya da hastane içi sunucuda çalıştırır.
- `.github/workflows/deploy-hf-space.yml`: `HF_TOKEN` secret'ı ve `HF_SPACE` değişkeni
  tanımlanınca API'yi Hugging Face Space'e otomatik yükler. `BONESCAN_API_KEY` secret'ı
  tanımlanırsa Space'e de eklenir ve API anahtarsız istekleri reddeder.
- `extension/`: Chrome eklentisi. Kurulum için `extension/README.md`.

Streamlit uygulaması (`app.py`) bu eklemelerden etkilenmez.

