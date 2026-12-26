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

### Kendi bilgisayarında çalıştırma (Google Cloud gerekmez)

Windows'ta `yerel_baslat.bat` dosyasını çift tıklayın. İlk seferde sanal ortamı kurar ve
modelleri indirir (toplam yaklaşık 10 GB); sonrakilerde doğrudan başlar. Eklenti ayarlarında
**yerel adresi kullan** > **Kaydet**. Python 3.11 veya üstü gerekir.

- Üç okuyucu için 16 GB bellek önerilir. Yetmezse `yerel_baslat.bat --hafif` MSK-LLaVA'yı
  kapatır; YOLOv7, ConvNeXt ve Faster R-CNN çalışır.
- Başka sistemlerde: `pip install torch torchvision -r requirements-api.txt -r requirements-msk.txt`
  ve `python tools/yerel_sunucu.py`.

## İkinci yer gösterici: Faster R-CNN

`locator.py`, [Fracture Check](https://huggingface.co/akinchanJain7/fracture-detection-model) projesinin
dedektörünü kullanır (MIT lisansı, 173 MB, ilk açılışta iner ve özeti doğrulanır). ConvNeXt "kırık var"
deyince yeşil kutu çizer. YOLOv7'nin kutularını silmez, oylamaya katılmaz. `BONESCAN_LOCATOR=0` kapatır.

| FracAtlas filmleri | YOLOv7 doğru yer | YOLOv7 + Faster R-CNN | Normal filmde yeşil kutu |
|---|---|---|---|
| Faster R-CNN'in görmediği 150 film | 52/75 | 69/75 | 4/75 |
| ConvNeXt'in de görmediği 78 film | 13/15 | 14/15 | 4/63 |

İlk satırda ConvNeXt filmlerin çoğunu eğitimde görmüştü, yani sonuç iyimserdir. İkinci satır adil ama
yalnızca 15 kırık içerir. İmplantlı filmler hariçtir; dedektör implantı kırık diye kutulayabilir ve
çocuklarda büyüme plağında yanlış kutu verebilir.

## Üçüncü okuyucu: MSK-LLaVA ve oylama

`vlm_reader.py`, [MSK-LLaVA](https://huggingface.co/ECOFRI/MSK-LLaVA) (arXiv 2611.39669) modelinin
yazdığı rapordan yalnızca "kırık var / yok" oyunu alır. `BONESCAN_MSK=1` ile açılır, varsayılan
kapalıdır; Cloud Run ayarındaki 4 GB bellek bu model için yetmez.

| Oy | Eklentide | FracAtlas'taki kırık oranı |
|---|---|---|
| 2-3 | Kırık şüphesi | 45 filmin 42'si |
| 1 | Hekim baksın | 19 filmin 6'sı |
| 0 | Bulgu yok (kırığı dışlamaz) | 36 filmin 2'si |

Ölçüm: ConvNeXt'in eğitiminde kullanılmayan FracAtlas test bölümünden rastgele 50 kırık ve 50 normal
film (implantlı ve çoklu çekimler hariç), bu API'deki görüntü işleme adımlarıyla, YOLO eşiği 0,05,
parçalı tarama kapalı. "En az iki oy" kuralı kırıkların 42/50'sini yakaladı, normallerin 47/50'sine
kırık demedi. Sınırlar: kural aynı 100 filmde seçildi, YOLOv7'nin eğitim verisi bilinmiyor, kırık oranı
gerçek hayattakinden yüksek ve FracAtlas etiketlerinde hatalar var (ör. IMG0000477). Küçük kırıkların
bir kısmı üç okuyucudan da kaçıyor. Araştırma amaçlıdır; tanı için kullanılmaz.

**Lisans:** MSK-LLaVA ağırlıkları CC BY-NC 4.0'dır, ticari kullanım yasaktır. Ağırlıklar bu depoda yoktur.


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
