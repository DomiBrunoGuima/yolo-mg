"""
Captura de frames RTSP para dataset YOLO.
Suporta múltiplas câmeras Intelbras em paralelo com reconexão automática.
"""

import cv2
import yaml
import time
import logging
import threading
import sys
import os
from pathlib import Path
from datetime import datetime

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

stop_event = threading.Event()


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def open_capture(url: str, rtsp_transport: str) -> cv2.VideoCapture:
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{rtsp_transport}"
    cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    cap.set(cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10_000)
    cap.set(cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5_000)
    return cap


def capture_camera(camera: dict, config: dict) -> None:
    name = camera["name"]
    url = camera["url"]
    output_dir = Path(config["output_dir"]) / name
    output_dir.mkdir(parents=True, exist_ok=True)

    interval: float = config.get("capture_interval", 2.0)
    reconnect_delay: float = config.get("reconnect_delay", 5.0)
    max_attempts: int = config.get("max_reconnect_attempts", 0)
    jpeg_quality: int = config.get("jpeg_quality", 90)
    rtsp_transport: str = config.get("rtsp_transport", "tcp")
    encode_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]

    log = logging.getLogger(name)
    attempt = 0

    while not stop_event.is_set():
        if max_attempts and attempt >= max_attempts:
            log.error("Limite de tentativas atingido. Encerrando câmera.")
            break

        attempt += 1
        log.info(f"Conectando... (tentativa {attempt})")

        cap = open_capture(url, rtsp_transport)

        if not cap.isOpened():
            log.warning(f"Falha ao conectar. Nova tentativa em {reconnect_delay}s.")
            cap.release()
            stop_event.wait(reconnect_delay)
            continue

        log.info("Conectado. Iniciando captura.")
        attempt = 0  # zera contador ao conectar com sucesso
        last_capture = 0.0
        consecutive_failures = 0

        while not stop_event.is_set():
            ret, frame = cap.read()

            if not ret:
                consecutive_failures += 1
                if consecutive_failures >= 5:
                    log.warning("Muitas falhas consecutivas. Reconectando...")
                    break
                time.sleep(0.1)
                continue

            consecutive_failures = 0
            now = time.monotonic()

            if now - last_capture >= interval:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filepath = output_dir / f"{timestamp}.jpg"
                cv2.imwrite(str(filepath), frame, encode_params)
                last_capture = now

        cap.release()

        if not stop_event.is_set():
            log.info(f"Reconectando em {reconnect_delay}s...")
            stop_event.wait(reconnect_delay)

    log.info("Captura encerrada.")


def main() -> None:
    config = load_config()
    cameras = [c for c in config.get("cameras", []) if c.get("enabled", True)]

    if not cameras:
        logging.error("Nenhuma câmera habilitada em config.yaml.")
        sys.exit(1)

    threads: list[threading.Thread] = []
    for camera in cameras:
        t = threading.Thread(
            target=capture_camera,
            args=(camera, config),
            name=camera["name"],
            daemon=True,
        )
        t.start()
        threads.append(t)
        logging.info(f"Thread iniciada: {camera['name']}")

    logging.info(
        f"{len(cameras)} câmera(s) ativas. "
        f"Salvando em '{config.get('output_dir', 'dataset')}/'. "
        "Pressione Ctrl+C para parar."
    )

    try:
        # Loop curto para o Ctrl+C funcionar no Windows
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        logging.info("Encerrando captura (Ctrl+C)...")
        stop_event.set()

    for t in threads:
        t.join(timeout=10)

    logging.info("Todas as câmeras encerradas.")


if __name__ == "__main__":
    main()
