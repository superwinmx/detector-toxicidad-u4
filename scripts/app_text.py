import os
import re
import time
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

MODEL_PATH = os.path.join("scripts", "modelos", "modelo_ofensivo.joblib")
t_inicio_carga = time.perf_counter()
model = joblib.load(MODEL_PATH)
tiempo_carga_ms = (time.perf_counter() - t_inicio_carga) * 1000
print(f"[INFO] Modelo cargado desde {MODEL_PATH} en {tiempo_carga_ms:.2f} ms")

app = FastAPI(
    title="API Detector de Lenguaje Ofensivo",
    version="1.0",
    description="Servicio de clasificación de toxicidad en texto basado en TF-IDF."
)

class TextPayload(BaseModel):
    text: str = Field(..., example="You are completely stupid")

def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\brt\b", " ", text)
    text = re.sub(r"[^a-záéíóúüñ0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

HTML_PAGE = """<!DOCTYPE html>
<html lang="es">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Detector de Lenguaje Ofensivo (FastAPI)</title>
    <style>
        body { font-family: Arial, sans-serif; background: #f4f6f9; display: flex; justify-content: center; padding-top: 50px; }
        .card { background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 12px rgba(0,0,0,0.1); width: 100%; max-width: 500px; }
        h2 { margin-top: 0; color: #333; }
        textarea { width: 100%; height: 100px; padding: 10px; border: 1px solid #ccc; border-radius: 6px; font-size: 15px; box-sizing: border-box; }
        button { width: 100%; padding: 12px; margin-top: 15px; background: #059669; color: white; border: none; border-radius: 6px; font-size: 16px; cursor: pointer; }
        button:hover { background: #047857; }
        .resultado { margin-top: 20px; padding: 15px; border-radius: 6px; display: none; }
        .ofensivo { background: #fee2e2; color: #991b1b; border: 1px solid #f87171; }
        .seguro { background: #dcfce7; color: #166534; border: 1px solid #4ade80; }
        .meta { font-size: 12px; color: #666; margin-top: 15px; }
    </style>
</head>
<body>
    <div class="card">
        <h2>Validador de Lenguaje Ofensivo</h2>
        <p>Introduce una palabra o frase (en inglés) para validar si es ofensiva:</p>
        <textarea id="textoInput" placeholder="Ej. Have a wonderful day! / You are an idiot"></textarea>
        <button onclick="validarTexto()">Validar</button>
        <div id="cajaResultado" class="resultado"></div>

    </div>
    <script>
        async function validarTexto() {
            const texto = document.getElementById("textoInput").value.trim();
            const caja = document.getElementById("cajaResultado");
            if (!texto) { alert("Por favor escribe un texto primero."); return; }
            const resp = await fetch("/predict_text", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ text: texto })
            });
            const data = await resp.json();
            caja.style.display = "block";
            if (data.label === "ofensivo") {
                caja.className = "resultado ofensivo";
                caja.innerHTML = "<strong>Resultado: LENGUAJE OFENSIVO</strong><br>Probabilidad ofensivo: " + (data.p_ofensivo * 100).toFixed(1) + "%<br>Latencia: " + data.latencia_inferencia_ms + " ms";
            } else {
                caja.className = "resultado seguro";
                caja.innerHTML = "<strong>Resultado: NO OFENSIVO</strong><br>Probabilidad no ofensivo: " + (data.p_no_ofensivo * 100).toFixed(1) + "%<br>Latencia: " + data.latencia_inferencia_ms + " ms";
            }
        }
    </script>
</body>
</html>"""

@app.get("/", response_class=HTMLResponse)
def home():
    return HTML_PAGE

@app.get("/health")
def health():
    return {
        "status": "API activa",
        "tiempo_carga_modelo_ms": round(tiempo_carga_ms, 2),
        "endpoints": ["/", "/health", "/docs", "/predict_text"]
    }

@app.post("/predict_text")
def predict_text(payload: TextPayload):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío.")

    texto_limpio = clean_text(text)

    t_inf = time.perf_counter()
    proba = model.predict_proba([texto_limpio])[0]
    pred = int(np.argmax(proba))
    latencia_inferencia_ms = (time.perf_counter() - t_inf) * 1000

    return {
        "label": "ofensivo" if pred == 1 else "no_ofensivo",
        "p_no_ofensivo": round(float(proba[0]), 4),
        "p_ofensivo": round(float(proba[1]), 4),
        "latencia_inferencia_ms": round(latencia_inferencia_ms, 3),
        "text": text
    }