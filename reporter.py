"""
Gera relatório Excel a partir dos CSVs de registros.

Uso:
    python reporter.py                  # relatório de hoje
    python reporter.py --date 2025-06-04
    python reporter.py --all            # todos os registros disponíveis
"""

import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.utils import get_column_letter

REPORTS_DIR = Path("reports")

HEADER_FILL  = PatternFill("solid", fgColor="1F4E79")
HEADER_FONT  = Font(color="FFFFFF", bold=True)
ALT_FILL     = PatternFill("solid", fgColor="D6E4F0")
ENTRADA_FILL = PatternFill("solid", fgColor="C6EFCE")   # verde claro
SAIDA_FILL   = PatternFill("solid", fgColor="FFDDC1")   # laranja claro


# ---------------------------------------------------------------------------
# Leitura dos CSVs
# ---------------------------------------------------------------------------

def load_records(date_filter: str | None = None) -> list[dict]:
    records = []
    csvs = sorted(REPORTS_DIR.glob("registros_*.csv"))
    if date_filter:
        csvs = [c for c in csvs if date_filter in c.name]
    for csv_path in csvs:
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                records.append(row)
    return records


# ---------------------------------------------------------------------------
# Cálculo de pares entrada/saída
# ---------------------------------------------------------------------------

def build_pairs(records: list[dict]) -> list[dict]:
    """
    Agrupa registros em pares ENTRADA + SAIDA por placa.
    Retorna lista de dicts com: placa, entrada, saida, permanencia.
    """
    # Agrupa por placa mantendo ordem cronológica
    by_plate: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        by_plate[r.get("placa", "")].append(r)

    pairs = []
    for plate, events in by_plate.items():
        pending_entry: dict | None = None
        for ev in events:
            tipo = ev.get("tipo", "").upper()
            ts_str = f"{ev.get('data', '')} {ev.get('hora', '')}"
            try:
                ts = datetime.strptime(ts_str.strip(), "%Y-%m-%d %H:%M:%S")
            except ValueError:
                continue

            if tipo == "ENTRADA":
                pending_entry = {"placa": plate, "entrada": ts, "saida": None}
            elif tipo == "SAIDA" and pending_entry:
                pending_entry["saida"] = ts
                delta = ts - pending_entry["entrada"]
                pending_entry["permanencia"] = _fmt_duration(delta)
                pairs.append(pending_entry)
                pending_entry = None

        # Entrada sem saída correspondente
        if pending_entry:
            pending_entry["saida"] = None
            pending_entry["permanencia"] = "—"
            pairs.append(pending_entry)

    pairs.sort(key=lambda p: p["entrada"])
    return pairs


def _fmt_duration(delta: timedelta) -> str:
    total = int(delta.total_seconds())
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {s:02d}s"


# ---------------------------------------------------------------------------
# Helpers de formatação do Excel
# ---------------------------------------------------------------------------

def style_header(ws, row: int, cols: int) -> None:
    for col in range(1, cols + 1):
        cell = ws.cell(row=row, column=col)
        cell.fill = HEADER_FILL
        cell.font = HEADER_FONT
        cell.alignment = Alignment(horizontal="center")


def auto_width(ws) -> None:
    for col in ws.columns:
        max_len = max((len(str(c.value or "")) for c in col), default=10)
        ws.column_dimensions[get_column_letter(col[0].column)].width = max_len + 4


# ---------------------------------------------------------------------------
# Geração do Excel
# ---------------------------------------------------------------------------

def build_excel(records: list[dict], output_path: Path) -> None:
    wb = openpyxl.Workbook()

    # ------------------------------------------------------------------
    # Aba 1: Todos os registros brutos
    # ------------------------------------------------------------------
    ws1 = wb.active
    ws1.title = "Registros"

    headers1 = ["Data", "Hora", "Placa", "Confiança", "Tipo", "Imagem"]
    ws1.append(headers1)
    style_header(ws1, 1, len(headers1))

    for i, r in enumerate(records, start=2):
        tipo = r.get("tipo", "").upper()
        ws1.append([
            r.get("data", ""),
            r.get("hora", ""),
            r.get("placa", ""),
            r.get("confianca", ""),
            tipo,
            r.get("imagem", ""),
        ])
        fill = ENTRADA_FILL if tipo == "ENTRADA" else (SAIDA_FILL if tipo == "SAIDA" else ALT_FILL)
        for col in range(1, len(headers1) + 1):
            ws1.cell(row=i, column=col).fill = fill

    auto_width(ws1)

    # ------------------------------------------------------------------
    # Aba 2: Pares entrada/saída com permanência
    # ------------------------------------------------------------------
    ws2 = wb.create_sheet("Entrada e Saída")

    headers2 = ["Placa", "Data Entrada", "Hora Entrada", "Data Saída", "Hora Saída", "Permanência"]
    ws2.append(headers2)
    style_header(ws2, 1, len(headers2))

    pairs = build_pairs(records)
    for i, p in enumerate(pairs, start=2):
        entrada = p["entrada"]
        saida   = p.get("saida")
        ws2.append([
            p["placa"],
            entrada.strftime("%Y-%m-%d"),
            entrada.strftime("%H:%M:%S"),
            saida.strftime("%Y-%m-%d") if saida else "—",
            saida.strftime("%H:%M:%S") if saida else "ainda dentro",
            p["permanencia"],
        ])
        fill = ALT_FILL if i % 2 == 0 else PatternFill()
        for col in range(1, len(headers2) + 1):
            ws2.cell(row=i, column=col).fill = fill

    auto_width(ws2)

    # ------------------------------------------------------------------
    # Aba 3: Resumo por placa
    # ------------------------------------------------------------------
    ws3 = wb.create_sheet("Resumo por Placa")

    count_by_plate: dict[str, int] = defaultdict(int)
    visits: dict[str, int] = defaultdict(int)   # pares completos
    first_seen: dict[str, str] = {}
    last_seen: dict[str, str] = {}

    for r in records:
        p = r.get("placa", "")
        ts = f"{r.get('data', '')} {r.get('hora', '')}"
        count_by_plate[p] += 1
        if p not in first_seen:
            first_seen[p] = ts
        last_seen[p] = ts

    for pair in pairs:
        if pair.get("saida"):
            visits[pair["placa"]] += 1

    headers3 = ["Placa", "Eventos", "Visitas completas", "Primeira vez", "Última vez"]
    ws3.append(headers3)
    style_header(ws3, 1, len(headers3))

    for i, (plate, count) in enumerate(sorted(count_by_plate.items(), key=lambda x: -x[1]), start=2):
        ws3.append([plate, count, visits[plate], first_seen[plate], last_seen[plate]])
        if i % 2 == 0:
            for col in range(1, len(headers3) + 1):
                ws3.cell(row=i, column=col).fill = ALT_FILL

    auto_width(ws3)

    # ------------------------------------------------------------------
    # Aba 4: Frequência por hora
    # ------------------------------------------------------------------
    ws4 = wb.create_sheet("Frequência por Hora")

    count_by_hour: dict[str, int] = defaultdict(int)
    for r in records:
        if r.get("tipo", "").upper() == "ENTRADA":
            hora = r.get("hora", "00:00:00")[:2]
            count_by_hour[hora] += 1

    headers4 = ["Hora", "Entradas"]
    ws4.append(headers4)
    style_header(ws4, 1, len(headers4))

    for hora in sorted(count_by_hour):
        ws4.append([f"{hora}:00", count_by_hour[hora]])

    auto_width(ws4)

    wb.save(output_path)
    print(f"Relatório gerado: {output_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Gera relatório Excel de placas")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--date", help="Data no formato YYYY-MM-DD (padrão: hoje)")
    group.add_argument("--all", action="store_true", help="Todos os registros disponíveis")
    args = parser.parse_args()

    if args.all:
        date_filter = None
        label = "completo"
    else:
        date_filter = args.date or datetime.now().strftime("%Y-%m-%d")
        label = date_filter

    records = load_records(date_filter)

    if not records:
        print(f"Nenhum registro encontrado para: {label}")
        return

    print(f"{len(records)} registro(s) encontrado(s).")

    REPORTS_DIR.mkdir(exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = REPORTS_DIR / f"relatorio_{label}_{ts}.xlsx"
    build_excel(records, output)


if __name__ == "__main__":
    main()
