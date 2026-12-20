"""Etap 5 — warstwa bazy danych SQLite (zapis i odczyt predykcji)."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone

from config import DB_FILE

SCHEMA = '''
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    input_data TEXT NOT NULL,
    model_name TEXT NOT NULL,
    prediction TEXT NOT NULL,
    probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1)
)
'''


def connect():
    """Nowe połączenie. Zamykaj od razu — inaczej na Windows plik zostaje zablokowany."""
    return sqlite3.connect(DB_FILE)


def init_db():
    """Utwórz tabelę, jeśli nie istnieje. Idempotentne."""
    with closing(connect()) as conn, conn:
        conn.execute(SCHEMA)


def save_prediction(data, model_name, prediction, probability):
    """Zapisz jedną poprawną predykcję. Waliduje prawdopodobieństwo 0–1."""
    probability = float(probability)
    if not 0.0 <= probability <= 1.0:
        raise ValueError(f'probability musi być z zakresu 0–1, jest {probability}')
    if not data:
        raise ValueError('input_data nie może być puste')

    with closing(connect()) as conn, conn:
        conn.execute(
            'INSERT INTO predictions (created_at, input_data, model_name, prediction, probability) '
            'VALUES (?, ?, ?, ?, ?)',
            (
                datetime.now(timezone.utc).isoformat(),
                json.dumps(data, ensure_ascii=False),
                str(model_name),
                str(prediction),
                probability,
            ),
        )


def history(limit=50):
    """Ostatnie predykcje, od najnowszych."""
    with closing(connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            'SELECT * FROM predictions ORDER BY id DESC LIMIT ?',
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
