# Backend BISINDO (FastAPI)

Backend API untuk prediksi huruf BISINDO A‑Z dari 84 fitur tangan.

## Prasyarat
- Python 3.10+

## Menjalankan Backend
```powershell
cd C:\Users\Dewi\Downloads\Proyek_BISINDO\Proyek_BISINDO\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app:app --reload --port 8000
```

## File Penting
- `app.py` FastAPI server
- `requirements.txt` dependensi
- `model_bisindo.pkl` dan `scaler_bisindo.pkl` berada di root proyek

## API
- `GET /health`
- `POST /predict`  
  Body:
  ```json
  { "features": [84 angka] }
  ```

## Catatan
- Jika kamera tidak tampil, pastikan tidak ada aplikasi lain yang memakai kamera.
- Jika muncul peringatan versi scikit‑learn, samakan versi dengan saat model dilatih.
