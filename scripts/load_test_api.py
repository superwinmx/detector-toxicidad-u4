import os
import time
import statistics
import concurrent.futures
import requests

URL = "http://127.0.0.1:8001/predict_text"
RESULTS_PATH = os.path.join("resultados", "load_test_resultados.txt")

payload = {
    "text": "Mensaje de prueba para evaluación de rendimiento"
}

TOTAL_REQUESTS = 500
CONCURRENCY = 25

latencies = []
success = 0
errors = 0

def send_request():
    global success, errors
    start = time.time()
    try:
        r = requests.post(URL, json=payload, timeout=5)
        latency = (time.time() - start) * 1000
        latencies.append(latency)
        if r.status_code == 200:
            success += 1
        else:
            errors += 1
    except Exception:
        errors += 1

start_time = time.time()

with concurrent.futures.ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
    futures = [executor.submit(send_request) for _ in range(TOTAL_REQUESTS)]
    concurrent.futures.wait(futures)

total_time = time.time() - start_time

quantiles = statistics.quantiles(latencies, n=100)
p50 = quantiles[49]
p95 = quantiles[94]
p99 = quantiles[98]
throughput = TOTAL_REQUESTS / total_time

resumen = (
    f"\n=== Load test (API texto) ===\n"
    f"URL: {URL}\n"
    f"Total solicitudes: {TOTAL_REQUESTS}\n"
    f"Concurrencia: {CONCURRENCY}\n"
    f"Tiempo total (s): {round(total_time, 2)}\n"
    f"Throughput (req/s): {round(throughput, 2)}\n"
    f"HTTP 200: {success}\n"
    f"Errores: {errors}\n"
    f"--- Latencias (ms) ---\n"
    f"Promedio: {round(statistics.mean(latencies), 2)}\n"
    f"p50: {round(p50, 2)}\n"
    f"p95: {round(p95, 2)}\n"
    f"p99: {round(p99, 2)}\n"
)

print(resumen)
os.makedirs("resultados", exist_ok=True)
with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    f.write(resumen)
print(f"[OK] Resultados guardados en: {RESULTS_PATH}")