# Neural Canvas

React + TypeScript drawing canvas and a FastAPI backend for the trained Quick, Draw CNN in `train/cnn.pth`. Drawing strokes are sent to the API, which returns the top class probabilities and feature maps from the model's stem and three convolutional stages.

## Run locally

On Windows, double-click `run.bat` to install missing dependencies and open the frontend and API in separate terminal windows.

Install the frontend dependencies and start Vite from its own folder:

```powershell
cd frontend
npm install
npm run dev
```

In another terminal, install Python dependencies and start FastAPI from the project root:

```powershell
python -m pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open `http://localhost:5173`. The frontend expects the API at `http://localhost:8000`; set `VITE_API_URL` to override it.

The model checkpoint and `train/data.npz` should remain in their current locations. The backend uses the class names stored in the dataset and loads the provided checkpoint at startup.
