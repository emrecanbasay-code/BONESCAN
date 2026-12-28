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

Windows'ta `yerel_baslat.bat` dosyasını çift tıklayın. İlk seferde sanal ortamı kurar ve modelleri
indirir (yaklaşık 0,5 GB, ayrıca Python paketleri); sonrakilerde doğrudan başlar. Eklenti ayarlarında
**yerel adresi kullan** > **Kaydet**. Python 3.11 veya üstü gerekir, ekran kartı gerekmez, sunucu
yaklaşık 2,5 GB bellek kullanır.

Başka sistemlerde: `pip install torch torchvision -r requirements-api.txt` ve `python tools/yerel_sunucu.py`.

### Evdeki bilgisayara dışarıdan bağlanma (ngrok)

`yerel_baslat.bat --internet`, sunucuya ngrok ile sabit bir HTTPS adresi verir. Modemde port açmak ya da
IP adresi vermek gerekmez.

1. [ngrok](https://ngrok.com) hesabı açın (ücretsiz) ve [Windows uygulamasını](https://ngrok.com/download/windows) kurun.
2. `yerel_baslat.bat --internet` çalıştırın. İlk seferde ngrok anahtarını (authtoken) sorar.
3. Pencerede yazan adresi ve şifreyi eklenti ayarlarına girin. Şifre `sifre.txt` dosyasında kalır;
   değiştirmek için dosyayı silip yeniden başlatın.

Tünel şifresiz açılmaz. Bilgisayar açık kalmalıdır. Ücretsiz planda ayda 1 GB veri ve 20.000 istek
[sınırı](https://ngrok.com/docs/pricing-limits/free-plan-limits) var. Görüntüler ngrok sunucularından geçer;
kurum onayı olmadan hasta grafisi göndermeyin.

## İkinci yer gösterici: Faster R-CNN

`locator.py`, [Fracture Check](https://huggingface.co/akinchanJain7/fracture-detection-model) projesinin
dedektörünü kullanır (MIT lisansı, 173 MB, ilk açılışta iner ve özeti doğrulanır). ConvNeXt "kırık var"
deyince yeşil kutu çizer. YOLOv7'nin kutularını silmez, durumu değiştirmez. `BONESCAN_LOCATOR=0` kapatır.

| FracAtlas filmleri | YOLOv7 doğru yer | YOLOv7 + Faster R-CNN | Normal filmde yeşil kutu |
|---|---|---|---|
| Faster R-CNN'in görmediği 150 film | 52/75 | 69/75 | 4/75 |
| ConvNeXt'in de görmediği 78 film | 13/15 | 14/15 | 4/63 |

İlk satırda ConvNeXt filmlerin çoğunu eğitimde görmüştü, yani sonuç iyimserdir. İkinci satır adil ama
yalnızca 15 kırık içerir. İmplantlı filmler hariçtir; dedektör implantı kırık diye kutulayabilir ve
çocuklarda büyüme plağında yanlış kutu verebilir.

## İki modelin birlikte sonucu (FracAtlas)

YOLOv7 yeri, ConvNeXt kırık olasılığını verir; çeliştiklerinde eklenti uyarır. 100 filmdeki
(50 kırık, 50 normal) sonuç:

| Kural | Yakalanan kırık | Doğru normal |
|---|---|---|
| YOLOv7 ya da ConvNeXt kırık diyor | 45/50 | 41/50 |
| İkisi de kırık diyor | 31/50 | 49/50 |

YOLOv7'nin eğitim verisi bilinmiyor ve FracAtlas etiketlerinde hatalar var (ör. IMG0000477).
Araştırma amaçlıdır; tanı için kullanılmaz.


## Bağımsız ölçüm (MURA)

ConvNeXt FracAtlas ile eğitildiği için oradaki sonucu iyimser olabilir. `tools/olc_mura.py`, YOLOv7 ve
ConvNeXt'i MURA doğrulama setinde ölçer. Yalnız yerel modeller çalışır, film bilgisayardan çıkmaz:

```bash
python tools/olc_mura.py --mura MURA_valid.zip --limit 100
```

MURA etiketi "kırık" değil "anormal"dir; implant ve artrit de anormal sayılır.
Sonuç (3.197 film, Aralık 2026): AUC ConvNeXt 0,744, YOLOv7 0,698.

| Kural | Anormali işaretleyen | Normale normal diyen |
|---|---|---|
| YOLOv7 | %49 | %79 |
| ConvNeXt | %77 | %53 |
| Biri kırık diyor | %85 | %43 |
| İkisi de kırık diyor | %41 | %89 |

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
