# BoneScan Chrome eklentisi

PACS ekranındayken eklenti ikonuna ya da **Alt+Shift+B**'ye basın. Ekran dondurulur ve
röntgen alanı otomatik bulunup seçili gösterilir. Doğruysa **Enter**'a basın; yanlışsa
fareyle yeniden çizin (**Esc**: iptal). Otomatik seçim bulamazsa alanı fareyle seçersiniz
(Enter: tüm ekran). Seçilen alan BoneScan API'sine gönderilir ve sonuç sağdaki panelde gösterilir.

### Sonuç ekranı

Streamlit uygulamasındaki her şey eklentide de var:

- **Durum ve özet:** kırık sayısı, ortalama ve en yüksek güven.
- **İkinci görüş (ConvNeXt):** grafinin genelinde kırık olasılığı. YOLO kutularını silmez;
  iki model çeliştiğinde uyarı verir (ör. "sınıflandırıcı kırık diyor ama YOLO yerini bulamadı").
- **Isı haritası (Grad-CAM):** sonuç görüntüsünün üstündeki kutuyla açılıp kapanır, yeniden analiz yapmaz.
- **Ayrıntılı sonuçlar:** her kutunun güveni, koordinatı ve hangi taramada bulunduğu.
- **Claude, GPT ve Gemini:** ayarlardan açılır, varsayılan kapalı. Açıkken görüntü bu şirketlere de gönderilir ve
  bütün okuyucuların oyu gösterilir: 2 ve üstü kırık şüphesi, 1 hekim baksın, 0 bulgu yok.
  Gemini varsayılan olarak oy vermez; okuması "oy vermez" notuyla gösterilir.
- **İkinci yer gösterici (yeşil kutu):** ConvNeXt kırık derse Faster R-CNN de yer gösterir. YOLO ile
  aynı yeri mi, farklı bir yeri mi gösterdiği yazılır. Oylamaya katılmaz.
- **Yüksek hassasiyetli (parçalı) tarama:** ayarlardan açılır, varsayılan kapalı. Analiz 4-6 kat uzar;
  yalnız parçalarda bulunan kutular mavi çizilir.

### Otomatik seçim nasıl çalışır

Model kullanılmaz; `autodetect.js` ekran görüntüsünde şu düzeni arar: solda küçük resim
paneli, üstte araç çubuğu, kalan alanda siyah zemin üzerinde gri röntgen. Panelin ve
araç çubuğunun uzun düz kenarlarını bulur, kalan alandaki gri görüntünün sınırlarını seçer.
Tarayıcıda 50 ms'den kısa sürer. Ayarlardan kapatılabilir.

### Köşe yazılarının karartılması

Gönderilmeden önce seçilen alandaki renkli işaretler (sarı/yeşil yazılar, ölçüm çizgileri)
ve koyu zemin üzerindeki beyaz yazılar (hasta adı, TC, tarih) siyaha boyanır. Sonuç
panelindeki görüntü, sunucuya giden karartılmış görüntüdür; kontrol edebilirsiniz.
Açık gri röntgenin üstüne yazılmış yazıları her zaman yakalayamaz.

## Kurulum (test için)

1. Chrome'da `chrome://extensions` adresini açın, sağ üstten **Geliştirici modu**nu açın.
2. **Paketlenmemiş öğe yükle** ile bu `extension/` klasörünü seçin.
3. Açılan ayarlar sayfasına API adresini (Cloud Run deploy özetindeki `https://bonescan-api-....run.app` adresi)
   ve API anahtarını girip **Kaydet**, ardından **Bağlantıyı test et**'e basın.
   BoneScan'i kendi bilgisayarınızda çalıştırıyorsanız **yerel adresi kullan**'a basıp kaydedin.

## Google Cloud olmadan çalıştırma

Proje klasöründeki `yerel_baslat.bat` dosyasını çift tıklayın ve siyah pencereyi açık bırakın.
Eklentideki API adresi `http://127.0.0.1:7860` olur. Sunucu yalnızca bu bilgisayardan erişilir;
dış okuyucular açılmadıkça görüntüler bilgisayardan çıkmaz. Ayrıntılar ana README'de.

## Hastane bilgisayarlarına dağıtım

Hastane Chrome'unda geliştirici modu genelde kapalıdır. İki seçenek:

- **Chrome Web Store, liste dışı (unlisted):** `extension/` klasörünü zip'leyip
  Chrome Web Store Developer Dashboard'a yükleyin (tek seferlik 5 $ kayıt ücreti).
  Liste dışı yayın yalnızca linki bilenlerce kurulabilir.
- **Bilgi işlem politikası:** Eklenti kimliği `ExtensionInstallForcelist` politikasıyla
  tüm bilgisayarlara zorunlu kurulabilir. Ayarları da `managed storage` ile dağıtmak
  isterseniz haber verin.

## Gizlilik notları

- Yalnızca seçtiğiniz alan gönderilir. Köşe yazıları karartılır, ama hasta adı / TC görünen
  bölgeleri yine de seçime dahil etmemeye çalışın.
- API görüntüleri diske yazmaz ve loglamaz. Cloud Run bağlantısı HTTPS'tir; yerel çalıştırmada görüntü bilgisayardan çıkmaz. **Claude, GPT ve Gemini'ye de sor** açıksa görüntü, sunucuda anahtarı olan şirketlere (Anthropic, OpenAI, Google) da gider.
- Cloud Run sunucusu varsayılan olarak Belçika'dadır (europe-west1), yani yurt dışıdır.
  KVKK açısından kurum onayı alınması önerilir; aynı Docker imajı hastane içi bir sunucuda da çalışır.
- Tanı amaçlı değildir.
