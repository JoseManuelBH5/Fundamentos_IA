import json
import random
from typing import Optional
import urllib.error
import urllib.request

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

# Pega aquí la clave única de tu proyecto en Machine Learning for Kids
ML4K_API_KEY = "596aa550-c399-11f1-9842-f941851621ecb6e20f2f-2292-4f79-ae4d-ff4e1c7cd129"


def _post_multipart_urllib(url: str, ruta_imagen: str, timeout: int = 6):
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    nombre_archivo = ruta_imagen.split("\\")[-1].split("/")[-1] or "imagen.jpg"

    with open(ruta_imagen, "rb") as f:
        contenido_binario = f.read()

    cuerpo = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="data"; filename="{nombre_archivo}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8") + contenido_binario + f"\r\n--{boundary}--\r\n".encode("utf-8")

    req = urllib.request.Request(
        url,
        data=cuerpo,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clasificar_imagen_ml4k(ruta_imagen: Optional[str], etiqueta_simulada: Optional[str] = None) -> dict:
    """
    Intenta consultar el servicio de Machine Learning for Kids si hay API key configurada.
    Usa `requests` si está disponible, `urllib.request` como alternativa sin dependencias externas,
    y cae en un simulador local si no hay clave o falla la conexión.
    """
    clave_limpia = ML4K_API_KEY.strip()
    if clave_limpia and clave_limpia != "PEGA_AQUI_TU_API_KEY" and ruta_imagen:
        url = f"https://machinelearningforkids.co.uk/api/scratch/{clave_limpia}/classify"
        try:
            data = None
            if REQUESTS_AVAILABLE:
                with open(ruta_imagen, "rb") as archivo:
                    resp = requests.post(url, files={"data": archivo}, timeout=6)
                if resp.ok:
                    data = resp.json()
            else:
                data = _post_multipart_urllib(url, ruta_imagen, timeout=6)

            if isinstance(data, list) and len(data) > 0:
                mejor = data[0]
                etiqueta = mejor.get("class_name") or mejor.get("label") or "Peaton_Estandar"
                confianza = float(mejor.get("confidence", 0.85))
                if confianza <= 1.0:
                    confianza = round(confianza * 100, 1)
                else:
                    confianza = round(confianza, 1)
                return {
                    "etiqueta": etiqueta,
                    "confianza": confianza,
                    "origen": "ML4K API",
                }
        except (OSError, ValueError, urllib.error.URLError):
            pass

    etiqueta_final = etiqueta_simulada or "Peaton_Estandar"
    confianza_simulada = round(random.uniform(85.0, 96.5), 1)
    return {
        "etiqueta": etiqueta_final,
        "confianza": confianza_simulada,
        "origen": "Simulador local",
    }
