"""Stałe projektu: cechy, target, etykiety, dopuszczalne zakresy."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent

FEATURES = [
    'EducationLevel',
    'ExperienceYears',
    'PreviousCompanies',
    'InterviewScore',
    'SkillScore',
    'RecruitmentStrategy',
]

TARGET = 'HiringDecision'

# 0 = historyczna decyzja negatywna, 1 = pozytywna (prezentacja zgodna z tematem 19)
LABELS = {0: 'Nie spełnia wymagań', 1: 'Spełnia wymagania'}

RANGES = {
    'EducationLevel': (1, 4),
    'ExperienceYears': (0, 15),
    'PreviousCompanies': (1, 5),
    'InterviewScore': (0, 100),
    'SkillScore': (0, 100),
    'RecruitmentStrategy': (1, 3),
}

DATA_FILE = ROOT / 'data' / 'recruitment.csv'
MODEL_FILE = ROOT / 'model.joblib'
DB_FILE = ROOT / 'predictions.sqlite3'
RESULTS_DIR = ROOT / 'results'


def load_model():
    """Wczytaj model z dysku. Rzuca wyjątek, gdy plik nie istnieje lub jest uszkodzony."""
    import joblib
    if not MODEL_FILE.exists():
        raise FileNotFoundError(f'Brak {MODEL_FILE.name}. Uruchom najpierw: python etap2_trening.py')
    return joblib.load(MODEL_FILE)


def dump_json(path, payload):
    """Zapisz JSON w UTF-8 z wcięciem 2 spacje."""
    Path(path).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
