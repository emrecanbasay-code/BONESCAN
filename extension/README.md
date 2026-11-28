# BoneScan Chrome eklentisi

PACS ekranındayken eklenti ikonuna ya da **Alt+Shift+B**'ye basın. Ekran dondurulur,
röntgen alanını fareyle seçersiniz (Enter: tüm ekran, Esc: iptal). Seçilen alan
BoneScan API'sine gönderilir ve sonuç sağdaki panelde gösterilir.

## Kurulum (test için)

1. Chrome'da `chrome://extensions` adresini açın, sağ üstten **Geliştirici modu**nu açın.
2. **Paketlenmemiş öğe yükle** ile bu `extension/` klasörünü seçin.
3. Açılan ayarlar sayfasına API adresini (Cloud Run deploy özetindeki `https://bonescan-api-....run.app` adresi)
   ve API anahtarını girip **Kaydet**, ardından **Bağlantıyı test et**'e basın.

## Hastane bilgisayarlarına dağıtım

Hastane Chrome'unda geliştirici modu genelde kapalıdır. İki seçenek:

- **Chrome Web Store, liste dışı (unlisted):** `extension/` klasörünü zip'leyip
  Chrome Web Store Developer Dashboard'a yükleyin (tek seferlik 5 $ kayıt ücreti).
  Liste dışı yayın yalnızca linki bilenlerce kurulabilir.
- **Bilgi işlem politikası:** Eklenti kimliği `ExtensionInstallForcelist` politikasıyla
  tüm bilgisayarlara zorunlu kurulabilir. Ayarları da `managed storage` ile dağıtmak
  isterseniz haber verin.

## Gizlilik notları

- Yalnızca seçtiğiniz alan gönderilir. Hasta adı / TC görünen bölgeleri seçime dahil etmeyin.
- API görüntüleri diske yazmaz ve loglamaz; bağlantı HTTPS'tir.
- Cloud Run sunucusu varsayılan olarak Belçika'dadır (europe-west1), yani yurt dışıdır.
  KVKK açısından kurum onayı alınması önerilir; aynı Docker imajı hastane içi bir sunucuda da çalışır.
- Tanı amaçlı değildir.
