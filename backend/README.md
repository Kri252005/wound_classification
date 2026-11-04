# WoundScope ML backend

Place the user-supplied, private artifacts in `backend/model/`:

```
model.weights.h5
config.json
metadata.json
```

They are deliberately not part of the frontend or this repository's public API. The service reconstructs the saved Keras graph from a complete config when available; otherwise it builds the exact supplied DenseNet169 training architecture and loads the supplied weights. It never uses a fake or randomly initialized classifier.

## Run

```powershell
# Run these commands from the project root
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
python -m uvicorn backend.main:app --reload --port 8000
```

If your terminal is already in the `backend` directory, start it with:

```powershell
python -m uvicorn main:app --reload --port 8000
```

The Vite development server proxies `/api/predict` to this service on port 8000.

`GET /health` reports whether model startup succeeded. `POST /predict` expects a `file` multipart field with JPG/JPEG/PNG image data.

```powershell
curl.exe -F "file=@C:\path\to\test-image.jpg" http://localhost:8000/predict
```
