import sqlite3
import json
from datetime import datetime, timezone
from pathlib import Path
DB = Path(__file__).resolve().parent / 'predictions.sqlite3'
def connect():
    return sqlite3.connect(DB)
def init_db():
    with connect() as conn:
        conn.execute('''CREATE TABLE IF NOT EXISTS predictions (id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, input_data TEXT NOT NULL, model_name TEXT NOT NULL, prediction TEXT NOT NULL, probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1))''')
def save_prediction(data, name, prediction, probability):
    with connect() as conn:
        conn.execute('INSERT INTO predictions (created_at,input_data,model_name,prediction,probability) VALUES (?,?,?,?,?)', (datetime.now(timezone.utc).isoformat(),json.dumps(data,ensure_ascii=False),name,prediction,float(probability)))
def history(limit=50):
    with connect() as conn:
        conn.row_factory=sqlite3.Row
        return [dict(r) for r in conn.execute('SELECT * FROM predictions ORDER BY id DESC LIMIT ?', (int(limit),))]
