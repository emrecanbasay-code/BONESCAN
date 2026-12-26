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

## Claude, GPT ve Gemini okuyucuları ve oylama

`cloud_readers.py` aynı grafiyi Claude'a, GPT'ye ve Gemini'ye, yerel modeller çalışırken aynı anda sorar.
Hiçbiri birbirinin ve yerel modellerin sonucunu görmez. Claude ve GPT, YOLOv7 ve ConvNeXt ile birlikte oy verir:
2 ve üstü oy kırık şüphesi, 1 oy hekim baksın, 0 oy bulgu yok. "Emin değil" oy sayılmaz ama yeşil
sonucu engeller. Yanıt gelmezse iki yerel modelle devam edilir.

**Gemini varsayılan olarak oy vermez.** Okuması ve kutusu gösterilir; tek başına "kırık" derse yalnızca
yeşil sonucu "hekim baksın"a çevirir. Nedeni: "2 ve üstü" kuralında oy veren sayısı arttıkça yanlış alarm
da artar. Örneğin her okuyucu normal filmlerin %10'unda birbirinden bağımsız yanılsa, en az iki yanlış oy
çıkma olasılığı dört okuyucuda %5, beşte %8 olur. Ölçüm Gemini'nin işe yaradığını gösterirse
`BONESCAN_GEMINI_VOTE=1` oyunu açar.

**Açmak için:** `anahtarlar.ornek.env` dosyasını `anahtarlar.env` adıyla kopyalayıp API anahtarlarını
yazın, sunucuyu yeniden başlatın, eklentide **Claude, GPT ve Gemini'ye de sor**'u açın. Varsayılan kapalıdır.

- **Gizlilik:** Açıkken görüntü, anahtarı girilen şirketlere (Anthropic, OpenAI, Google), yurt dışına gider. Kurum onayı olmadan
  hasta grafisi göndermeyin.
- **Gemini koşulları:** Google'ın [ek koşulları](https://ai.google.dev/gemini-api/terms) Gemini API'nin klinik
  uygulamada ve tıbbi tavsiye için kullanılmasını yasaklar; burada yalnızca araştırma içindir. Ücretsiz katmanda
  gönderilenler Google'ın ürünlerini geliştirmekte kullanılır ve insanlar okuyabilir. Varsayılan
  `gemini-4-carbon` yalnız ücretli katmanda çalışır; modeli değiştirirseniz projede faturalandırma açık olsun.
- **Ücret:** Her analiz API hesabınızdan harcar; Claude ve ChatGPT abonelikleri bunu kapsamaz.
- **İnternete açık sunucu:** `BONESCAN_API_KEY` ayarlanmadıkça bu okuyucular çalışmaz.
- **Ayarlar:** `BONESCAN_CLAUDE_MODEL`, `BONESCAN_GPT_MODEL`, `BONESCAN_GEMINI_MODEL`, `BONESCAN_LLM_EFFORT` (low, medium, high).

**Bu oylama henüz ölçülmedi.** Kendi anahtarınızla ölçmek için (ücretlidir, önce `--limit 10` deneyin):

```bash
python tools/olc_oylama.py --fracatlas ~/FracAtlas --limit 10
```

Betik kuralı Gemini'li ve Gemini'siz ayrı ayrı yazar. Gemini anahtarını sonradan eklerseniz daha önce
okunmuş filmler Claude ve GPT'ye yeniden gönderilmez.

Karşılaştırma için iki yerel modelin aynı 100 filmdeki sonucu (50 kırık, 50 normal, FracAtlas):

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
