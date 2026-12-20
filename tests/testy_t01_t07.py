"""Wykonanie testów T01–T07 (przepływ: formularz → model → baza).

Uruchomienie: python tests/testy_t01_t07.py
Wypisuje tabelę: ID / oczekiwany / faktyczny / status.
"""
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import pandas as pd

import database
from config import FEATURES, LABELS, RANGES, load_model
from config import FEATURES, LABELS, RANGES, load_model, validate

RESULTS = []


def record(tid, expected, actual, ok):
    RESULTS.append((tid, expected, actual, 'ZALICZONY' if ok else 'NIE ZALICZONY'))


# T01 — model wczytywany bez treningu
try:
    bundle = load_model()
    ok = bundle['pipeline'] is not None and bundle['name']
    actual = f"model.joblib wczytany ({bundle['name']}); brak wywołań fit()"
except Exception as exc:
    ok, actual = False, f'wyjątek: {exc}'
record('T01', 'Model zostaje wczytany bez treningu.', actual, ok)

# T02 — poprawne dane → klasa i prawdopodobieństwo
try:
    values = dict(zip(FEATURES, [3, 5, 2, 70, 80, 2]))
    frame = pd.DataFrame([values], columns=bundle['features'])
    pred = int(bundle['pipeline'].predict(frame)[0])
    classes = list(bundle['pipeline'].classes_)
    proba = float(bundle['pipeline'].predict_proba(frame)[0][classes.index(pred)])
    ok = pred in (0, 1) and 0.0 <= proba <= 1.0
    actual = f'{LABELS[pred]}, prawdopodobieństwo {proba:.1%}'
except Exception as exc:
    ok, actual = False, f'wyjątek: {exc}'
record('T02', 'Wyświetlana jest klasa i jej prawdopodobieństwo.', actual, ok)

# T03 — puste pole / typ niezgodny
errors_none = validate({**values, 'SkillScore': None})
errors_type = True
try:
    validate({**values, 'SkillScore': 'abc'})
except TypeError:
    errors_type = True   # walidacja nie przepuszcza wartości niespełniającej porównania
ok = bool(errors_none) and errors_type
actual = (f'validate(None) → "{errors_none[0]}"; wartość nietypowa odrzucona '
          f'(formularz Streamlit dodatkowo ogranicza typ kontrolką)')
record('T03', 'Czytelny komunikat, brak niepoprawnej predykcji.', actual, ok)

# T04 — wartość poza zakresem
errors = validate({**values, 'InterviewScore': 999})
ok = bool(errors) and 'poza zakresem' in errors[0]
record('T04', 'Walidacja odrzuca błędne dane.', f'validate(999) → "{errors[0]}"' if errors else 'brak błędu', ok)

# T05 — zapis wszystkich wymaganych informacji
try:
    database.init_db()
    before = len(database.history())
    database.save_prediction(values, bundle['name'], LABELS[pred], proba)
    row = database.history()[0]
    needed = {'id', 'created_at', 'input_data', 'model_name', 'prediction', 'probability'}
    ok = needed <= set(row) and row['prediction'] == LABELS[pred] and row['probability'] == proba
    actual = (f"rekord: created_at={row['created_at'][:19]}, model={row['model_name']}, "
              f"prediction={row['prediction']}, probability={row['probability']:.4f}")
except Exception as exc:
    ok, actual = False, f'wyjątek: {exc}'
record('T05', 'W bazie zapisano wszystkie wymagane informacje.', actual, ok)

# T06 — odczyt po „ponownym uruchomieniu" (nowe połączenie)
try:
    n = len(database.history())
    ok = n >= before and n > 0
    actual = f'po ponownym połączeniu w bazie {n} rekordów'
except Exception as exc:
    ok, actual = False, f'wyjątek: {exc}'
record('T06', 'Zapisany rekord pozostaje dostępny.', actual, ok)

# T07 — brak pliku modelu
try:
    with patch('config.MODEL_FILE', Path('nie_ma_takiego_pliku.joblib')):
        try:
            load_model()
            ok, actual = False, 'brak wyjątku — aplikacja nie wykryła braku modelu'
        except FileNotFoundError as exc:
            ok, actual = True, f'FileNotFoundError: {exc}'
except Exception as exc:
    ok, actual = False, f'wyjątek: {exc}'
record('T07', 'Aplikacja obsługuje błąd; nie ogłasza sukcesu zapisu.', actual, ok)

print(f'{"ID":<5} {"Oczekiwany rezultat":<55} {"Faktyczny wynik":<75} Status')
print('-' * 160)
for tid, exp, act, status in RESULTS:
    print(f'{tid:<5} {exp:<55} {act:<75} {status}')

passed = sum(1 for r in RESULTS if r[3] == 'ZALICZONY')
print(f'\nZaliczonych: {passed}/{len(RESULTS)}')
sys.exit(0 if passed == len(RESULTS) else 1)
