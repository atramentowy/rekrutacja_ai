"""Etap 3 — wybór modelu i zapis gotowego pipeline'u do model.joblib.

Uruchomienie: python etap3_wybor.py
Wejście: results/validation_results.csv + results/models/*.joblib (z etapu 2)
Wyjście: model.joblib + results/metadata.json (uzupełnione o wybór)
"""
import sys

import numpy as np
import pandas as pd
from joblib import dump, load

from config import MODEL_FILE, RESULTS_DIR

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

MODELS_DIR = RESULTS_DIR / 'models'


def choose():
    """Wybór po najwyższej średniej F1 w walidacji krzyżowej (nie po teście)."""
    val = pd.read_csv(RESULTS_DIR / 'validation_results.csv')
    best = val.iloc[0]
    print('Kryterium wyboru: średnie F1 w walidacji 5-fold na zbiorze treningowym.')
    print(val.to_string(index=False))
    return str(best['model'])


def save_best(name):
    fname = name.replace(' ', '_')
    src = MODELS_DIR / f'{fname}.joblib'
    if not src.exists():
        raise SystemExit(f'Brak {src}. Uruchom najpierw: python etap2_trening.py')

    bundle = load(src)
    pipe = bundle['pipeline']

    # zgodność przed zapisem i po odczycie — wymóg etapu 3
    dump(bundle, MODEL_FILE)
    reloaded = load(MODEL_FILE)

    X_probe = pd.DataFrame(
        [[3, 5, 2, 70, 80, 2]], columns=bundle['features'])
    before = pipe.predict(X_probe)
    after = reloaded['pipeline'].predict(X_probe)
    assert np.array_equal(before, after), 'Predykcje po zapisie i odczycie różnią się!'
    assert reloaded['features'] == bundle['features'], 'Utrata mapowania cech!'
    assert reloaded['classes'] == bundle['classes'], 'Utrata mapowania klas!'
    return reloaded, int(after[0])


def main():
    name = choose()
    bundle, probe = save_best(name)
    print(f'\nWybrany model: {name}')
    print(f'Zapisano: {MODEL_FILE.name} (pipeline: preprocessing + klasyfikator)')
    print(f'Cechy: {bundle["features"]}')
    print(f'Klasy: {bundle["classes"]}')
    print(f'Kontrola predykcji na obserwacji próbnej: klasa {probe}')
    print('Zgodność przed/po odczycie: OK')


if __name__ == '__main__':
    main()
