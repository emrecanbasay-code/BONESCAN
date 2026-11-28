#!/usr/bin/env bash
# BoneScan API için Google Cloud'u tek seferde hazırlar.
# Google Cloud Console'da sağ üstteki "Cloud Shell" simgesine tıklayıp şu komutla çalıştırın:
#   bash <(curl -fsSL https://raw.githubusercontent.com/emrecanbasay-code/bonescan/main/deploy/gcp/setup.sh)
# ya da dosyanın içeriğini Cloud Shell'e yapıştırın.
set -euo pipefail

PROJECT_ID="${PROJECT_ID:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-europe-west1}"
REPO="bonescan"
SA_NAME="bonescan-deployer"

if [ -z "$PROJECT_ID" ]; then
  echo "Proje seçili değil. Önce: gcloud config set project PROJE_ID" >&2
  exit 1
fi
SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
echo "Proje: $PROJECT_ID  Bölge: $REGION"

echo "1/4 Gerekli API'ler açılıyor (1-2 dk sürebilir)..."
gcloud services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com --project "$PROJECT_ID"

echo "2/4 Docker imaj deposu oluşturuluyor..."
gcloud artifacts repositories describe "$REPO" --location "$REGION" --project "$PROJECT_ID" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPO" --repository-format docker --location "$REGION" --project "$PROJECT_ID"

echo "3/4 Deploy için servis hesabı ve yetkiler..."
gcloud iam service-accounts describe "$SA_EMAIL" --project "$PROJECT_ID" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name "BoneScan GitHub deploy" --project "$PROJECT_ID"
for ROLE in roles/run.admin roles/artifactregistry.writer roles/iam.serviceAccountUser; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:$SA_EMAIL" --role "$ROLE" --condition=None >/dev/null
done

echo "4/4 Anahtar oluşturuluyor..."
KEY_FILE="$HOME/bonescan-deployer-key.json"
gcloud iam service-accounts keys create "$KEY_FILE" --iam-account "$SA_EMAIL" --project "$PROJECT_ID"

cat <<MSG

Hazır. GitHub'da repo > Settings > Secrets and variables > Actions altına ekleyin:

  Secret   GCP_SA_KEY        -> aşağıdaki JSON'un tamamı
  Variable GCP_PROJECT_ID    -> $PROJECT_ID
  Variable GCP_REGION        -> $REGION   (isteğe bağlı, varsayılan bu)
  Secret   BONESCAN_API_KEY  -> (zaten ekliyse dokunmayın)

----- GCP_SA_KEY (kopyalayın) -----
$(cat "$KEY_FILE")
-----------------------------------
Kopyaladıktan sonra anahtarı Cloud Shell'den silin:  rm $KEY_FILE
MSG
