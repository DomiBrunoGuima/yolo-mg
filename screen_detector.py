"""
Detector de placas via captura de tela.
Monitora continuamente a janela do SIM Next e registra todas as placas detectadas.

Uso:
    python screen_detector.py              # seleciona região interativamente
    python screen_detector.py --reset      # força nova seleção de região
"""

import csv
import logging
import argparse
import sys
import time
import tkinter as tk
import yaml
from datetime import datetime
from pathlib import Path

import cv2
import mss
import mss.tools
import numpy as np
from fast_alpr import ALPR
from PIL import Image, ImageTk

# ---------------------------------------------------------------------------
# Configurações
# ---------------------------------------------------------------------------
CAPTURE_INTERVAL   = 1.0   # segundos entre capturas
CONFIDENCE_MIN     = 0.60  # confiança mínima para registrar
DISAPPEAR_FRAMES   = 5     # frames sem detectar a placa para considerá-la fora do frame
MIN_STAY_SECONDS   = 120   # tempo mínimo dentro da empresa antes de aceitar uma SAÍDA
SIMILARITY_MAX     = 2     # máximo de caracteres diferentes para considerar a mesma placa
STATS_INTERVAL     = 300   # exibe resumo a cada N segundos (5 min)

REPORTS_DIR  = Path("reports")
EVIDENCE_DIR = Path("evidence")
REGION_FILE  = Path("screen_region.yaml")

# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("detector")


# ---------------------------------------------------------------------------
# Seletor de região via tkinter (sem depender de OpenCV GUI)
# ---------------------------------------------------------------------------

def select_region() -> dict:
    """Mostra print da tela e deixa o usuário arrastar para selecionar a área da câmera."""

    with mss.MSS() as sct:
        monitor = sct.monitors[1]
        shot = sct.grab(monitor)
        orig_w, orig_h = shot.width, shot.height
        pil_img = Image.frombytes("RGB", (orig_w, orig_h), shot.bgra, "raw", "BGRX")

    scale = min(1.0, 1400 / orig_w, 850 / orig_h)
    disp_w = int(orig_w * scale)
    disp_h = int(orig_h * scale)
    display = pil_img.resize((disp_w, disp_h), Image.LANCZOS)

    result: dict = {}
    state = {"x0": 0, "y0": 0, "rect": None}

    root = tk.Tk()
    root.title("Selecione a área da câmera — clique, arraste e FECHE a janela para confirmar")
    root.resizable(False, False)

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="crosshair")
    canvas.pack()

    tk_img = ImageTk.PhotoImage(display)
    canvas.create_image(0, 0, anchor="nw", image=tk_img)

    info = tk.Label(
        root,
        text="  Clique e arraste para selecionar a área da câmera. Feche a janela para confirmar.  ",
        bg="#FFFF00", font=("Arial", 10, "bold"),
    )
    info.pack(fill="x")

    def on_press(e):
        state["x0"], state["y0"] = e.x, e.y
        if state["rect"]:
            canvas.delete(state["rect"])

    def on_drag(e):
        if state["rect"]:
            canvas.delete(state["rect"])
        state["rect"] = canvas.create_rectangle(
            state["x0"], state["y0"], e.x, e.y,
            outline="red", width=2,
        )

    def on_release(e):
        x1 = min(state["x0"], e.x)
        y1 = min(state["y0"], e.y)
        x2 = max(state["x0"], e.x)
        y2 = max(state["y0"], e.y)
        result["region"] = {
            "left":   int(x1 / scale),
            "top":    int(y1 / scale),
            "width":  int((x2 - x1) / scale),
            "height": int((y2 - y1) / scale),
        }
        info.config(
            text=f"  Região: {result['region']}  — feche a janela para confirmar.  ",
            bg="#90EE90",
        )

    canvas.bind("<ButtonPress-1>",   on_press)
    canvas.bind("<B1-Motion>",       on_drag)
    canvas.bind("<ButtonRelease-1>", on_release)

    root.mainloop()

    if not result or result["region"]["width"] < 10 or result["region"]["height"] < 10:
        print("Nenhuma região válida selecionada. Encerrando.")
        sys.exit(1)

    region = result["region"]
    with open(REGION_FILE, "w", encoding="utf-8") as f:
        yaml.dump(region, f)

    log.info(f"Região salva em {REGION_FILE}: {region}")
    return region


def load_region(force_reset: bool = False) -> dict:
    if not force_reset and REGION_FILE.exists():
        with open(REGION_FILE, "r", encoding="utf-8") as f:
            region = yaml.safe_load(f)
        log.info(f"Usando região salva: {region}")
        return region
    return select_region()


# ---------------------------------------------------------------------------
# Captura de tela
# ---------------------------------------------------------------------------

def capture_frame(sct: mss.MSS, region: dict) -> np.ndarray:
    shot = sct.grab(region)
    return cv2.cvtColor(np.array(shot), cv2.COLOR_BGRA2BGR)


# ---------------------------------------------------------------------------
# CSV / evidências
# ---------------------------------------------------------------------------

def get_csv_path() -> Path:
    REPORTS_DIR.mkdir(exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    return REPORTS_DIR / f"registros_{today}.csv"


def ensure_csv_header(csv_path: Path) -> None:
    if not csv_path.exists():
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["data", "hora", "placa", "confianca", "tipo", "imagem"])


def save_evidence(frame: np.ndarray, plate: str) -> str:
    EVIDENCE_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = EVIDENCE_DIR / f"{ts}_{plate}.jpg"
    cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return str(path)


def register(csv_path: Path, plate: str, confidence: float, tipo: str, img: str) -> None:
    now = datetime.now()
    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([
            now.strftime("%Y-%m-%d"),
            now.strftime("%H:%M:%S"),
            plate,
            f"{confidence:.2f}",
            tipo,
            img,
        ])


# ---------------------------------------------------------------------------
# Pré-processamento de imagem
# ---------------------------------------------------------------------------

_SHARPEN_KERNEL = np.array([[0, -1, 0],
                             [-1,  5, -1],
                             [0, -1, 0]], dtype=np.float32)

def _upscale(frame: np.ndarray, scale: float = 2.0) -> np.ndarray:
    h, w = frame.shape[:2]
    return cv2.resize(frame, (int(w * scale), int(h * scale)),
                      interpolation=cv2.INTER_CUBIC)

def _sharpen(frame: np.ndarray) -> np.ndarray:
    return cv2.filter2D(frame, -1, _SHARPEN_KERNEL)

def _clahe(frame: np.ndarray) -> np.ndarray:
    """Realce adaptativo de contraste no canal de luminosidade."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = cl.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

def build_candidates(frame: np.ndarray) -> list[np.ndarray]:
    """
    Retorna versões progressivamente mais processadas do frame.
    O detector tenta cada uma em ordem e para na primeira que encontrar placa.
      1. Ampliado 2x + aguçado          ← geralmente suficiente
      2. Ampliado 2x + CLAHE + aguçado  ← ajuda em imagens escuras/lavadas
      3. Original (fallback)
    """
    up = _upscale(frame)
    return [
        _sharpen(up),
        _sharpen(_clahe(up)),
        frame,
    ]


# ---------------------------------------------------------------------------
# Normalização e similaridade
# ---------------------------------------------------------------------------

def normalize(text: str) -> str:
    return text.upper().replace("-", "").replace(" ", "").strip()


def _hamming(a: str, b: str) -> int:
    """Número de caracteres diferentes entre duas strings de mesmo tamanho."""
    if len(a) != len(b):
        return max(len(a), len(b))
    return sum(c1 != c2 for c1, c2 in zip(a, b))


def find_canonical(norm: str, visible: set[str]) -> str:
    """
    Procura entre as placas atualmente visíveis uma similar à lida agora.
    Agrupa variações ruidosas do OCR ('BDB2H76' e 'BDE2H76') como o mesmo veículo.
    Só compara contra placas que ainda estão no frame — evita confundir carros diferentes.
    """
    best_plate = norm
    best_diff  = SIMILARITY_MAX + 1

    for known in visible:
        diff = _hamming(norm, known)
        if diff <= SIMILARITY_MAX and diff < best_diff:
            best_diff  = diff
            best_plate = known

    return best_plate


import re as _re
# Placa antiga: ABC1234  |  Mercosul: ABC1D23
_PLATE_RE = _re.compile(r"^[A-Z]{3}(?:[0-9]{4}|[0-9][A-Z][0-9]{2})$")

def is_valid_plate(plate: str) -> bool:
    return bool(_PLATE_RE.match(plate))


# ---------------------------------------------------------------------------
# Loop principal
# ---------------------------------------------------------------------------

def run(region: dict) -> None:
    log.info("Carregando modelo ALPR (primeira vez pode demorar ~30s)...")
    alpr = ALPR()
    log.info("Modelo carregado.")

    csv_path = get_csv_path()
    ensure_csv_header(csv_path)

    # visible: placa → nº de frames consecutivos sem detecção (0 = visto neste frame)
    visible:     dict[str, int]   = {}
    plate_state: dict[str, str]   = {}  # placa → "ENTRADA" | "SAIDA"
    entry_time:  dict[str, float] = {}  # placa → timestamp de entrada
    total = 0
    last_stats = time.monotonic()

    log.info(f"Monitorando tela  |  Relatório: {csv_path}")
    log.info(f"Placa some por {DISAPPEAR_FRAMES}s sem detecção → evento encerrado")
    log.info("Pressione Ctrl+C para parar.\n")

    with mss.MSS() as sct:
        while True:
            t0 = time.monotonic()

            # 1. Captura
            try:
                frame = capture_frame(sct, region)
            except Exception as e:
                log.warning(f"Erro na captura: {e}")
                time.sleep(2)
                continue

            # 2. Detecção — tenta versões progressivamente processadas
            results = []
            for candidate in build_candidates(frame):
                try:
                    results = alpr.predict(candidate) or []
                except Exception as e:
                    log.warning(f"Erro na detecção: {e}")
                if results:
                    break

            now = t0

            # 3. Parseia as placas válidas deste frame → melhor confiança por canônica
            frame_plates: dict[str, float] = {}  # canonical → melhor conf
            for plate in (results or []):
                text     = plate.ocr.text
                raw_conf = plate.ocr.confidence
                conf = (sum(raw_conf) / len(raw_conf)
                        if isinstance(raw_conf, (list, tuple)) and raw_conf
                        else float(raw_conf or 0))

                if not text or conf < CONFIDENCE_MIN:
                    continue
                norm = normalize(text)
                if not is_valid_plate(norm):
                    log.debug(f"  Ignorado (formato inválido): {norm}")
                    continue

                # Agrupa com placa similar já visível (ruído do OCR)
                canonical = find_canonical(norm, set(visible))
                if canonical != norm:
                    log.debug(f"  {norm} → agrupado com {canonical}")

                if conf > frame_plates.get(canonical, 0):
                    frame_plates[canonical] = conf

            # 4. Atualiza contadores de ausência para placas não vistas neste frame
            for plate in list(visible):
                if plate not in frame_plates:
                    visible[plate] += 1
                    if visible[plate] >= DISAPPEAR_FRAMES:
                        del visible[plate]
                        log.debug(f"  {plate} saiu do campo de visão")

            # 5. Processa novas aparições
            for canonical, conf in frame_plates.items():
                just_appeared = canonical not in visible
                visible[canonical] = 0  # reseta ou adiciona

                if not just_appeared:
                    continue  # placa já estava no frame — mesmo evento, nada a fazer

                # Nova aparição: determina se é ENTRADA ou SAIDA
                estado = plate_state.get(canonical)

                if estado == "ENTRADA":
                    tempo_dentro = now - entry_time.get(canonical, now)
                    if tempo_dentro < MIN_STAY_SECONDS:
                        restante = int(MIN_STAY_SECONDS - tempo_dentro)
                        log.debug(f"  {canonical}: reentrada rápida ignorada ({restante}s para mínimo)")
                        continue
                    tipo = "SAIDA"
                else:
                    tipo = "ENTRADA"

                plate_state[canonical] = tipo
                if tipo == "ENTRADA":
                    entry_time[canonical] = now

                img_path = save_evidence(frame, canonical)
                register(csv_path, canonical, conf, tipo, img_path)
                total += 1

                icon = "→" if tipo == "ENTRADA" else "←"
                log.info(
                    f"  {icon} {tipo:<7}  PLACA: {canonical:<10}  confiança: {conf:.0%}"
                    f"  |  total hoje: {total}"
                )

            # 6. Stats periódicos
            if now - last_stats >= STATS_INTERVAL:
                log.info(
                    f"--- {datetime.now().strftime('%H:%M')} "
                    f"| Placas hoje: {total} "
                    f"| Visíveis agora: {len(visible)} ---"
                )
                last_stats = now

                new_csv = get_csv_path()
                if new_csv != csv_path:
                    csv_path = new_csv
                    ensure_csv_header(csv_path)
                    total = 0
                    log.info(f"Novo dia — novo arquivo: {csv_path}")

            # 7. Aguarda intervalo
            elapsed = time.monotonic() - t0
            wait = max(0.0, CAPTURE_INTERVAL - elapsed)
            if wait:
                time.sleep(wait)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Detector de placas via captura de tela")
    parser.add_argument("--reset", action="store_true",
                        help="Força nova seleção de região")
    args = parser.parse_args()

    print()
    print("╔══════════════════════════════════════════╗")
    print("║   Detector de Placas — Captura de Tela   ║")
    print("╚══════════════════════════════════════════╝")
    print()

    region = load_region(force_reset=args.reset)

    try:
        run(region)
    except KeyboardInterrupt:
        print()
        log.info("Encerrado pelo usuário.")
        log.info(f"Registros em: {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
