@echo off
rem BoneScan'i bu bilgisayarda calistirir. Google Cloud gerekmez.
rem Claude, GPT ve Gemini icin: anahtarlar.ornek.env dosyasina bakin.
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1

if not exist ".venv\Scripts\python.exe" (
  echo Ilk kurulum: 3-10 dakika surebilir.
  where py >nul 2>nul && (py -3 -m venv .venv) || (python -m venv .venv)
)
if not exist ".venv\Scripts\python.exe" (
  echo Python bulunamadi. https://www.python.org adresinden Python 3.11 veya ustunu kurun.
  pause
  exit /b 1
)
if not exist ".venv\kuruldu.txt" (
  call :kur || (echo Kurulum tamamlanamadi. Yukaridaki hataya bakin. & pause & exit /b 1)
  echo ok> ".venv\kuruldu.txt"
)
".venv\Scripts\python.exe" tools\yerel_sunucu.py %*
pause
exit /b

:kur
".venv\Scripts\python.exe" -m pip install --upgrade pip || exit /b 1
".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || exit /b 1
".venv\Scripts\python.exe" -m pip install -r requirements-api.txt || exit /b 1
exit /b 0
