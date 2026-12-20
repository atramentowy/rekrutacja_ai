"""Etap 2 — trening i porównanie 5 klasyfikatorów.

Uruchomienie: python etap2_trening.py
Wejście:  data/recruitment.csv + config.py
Wyjście:  results/validation_results.csv, results/test_results.csv,
          results/report_<modelu>.txt, results/confusion_<modelu>.png,
          results/model_comparison.png, results/metadata.json,
          results/models/<modelu>.joblib (5 pipeline'ów do etapu 3)
"""
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import (StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from config import DATA_FILE, FEATURES, LABELS, RANGES, RESULTS_DIR, TARGET

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

MODELS_DIR = RESULTS_DIR / 'models'

NUM_COLS = ['ExperienceYears', 'PreviousCompanies', 'InterviewScore', 'SkillScore']
CAT_COLS = ['EducationLevel', 'RecruitmentStrategy']


def load_clean():
    """Wczytaj CSV, oczyść, zwróć (X, y) oraz raport czyszczenia."""
    if not DATA_FILE.exists():
        raise SystemExit(f'Brak {DATA_FILE}. Pobierz CSV z Kaggle zgodnie z README.')
    df = pd.read_csv(DATA_FILE)

    report = {'n_original': len(df)}
    print(f'Wczytano: {df.shape[0]} wierszy x {df.shape[1]} kolumn')

    missing_cols = set(FEATURES + [TARGET]) - set(df.columns)
    if missing_cols:
        raise ValueError(f'Brak kolumn: {sorted(missing_cols)}; dostępne: {list(df.columns)}')

    # czyszczenie: duplikaty, nieprawidłowe etykiety, wartości poza zakresem
    df = df.drop_duplicates()
    for col in FEATURES:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=[TARGET])
    df = df[df[TARGET].isin([0, 1])]
    for col, (low, high) in RANGES.items():
        invalid = df[col].notna() & ~df[col].between(low, high)
        if invalid.any():
            print(f'{col}: wartości poza zakresem = {invalid.sum()} → NaN')
            df.loc[invalid, col] = np.nan
    df = df.dropna(subset=FEATURES)

    report['n_clean'] = len(df)
    print(f'Po czyszczeniu: {len(df)} wierszy (duplikaty i braki usunięte)')

    if len(df) < 30 or df[TARGET].value_counts().min() < 5:
        raise ValueError('Za mało obserwacji do walidacji stratyfikowanej 5-fold.')

    return df[FEATURES], df[TARGET].astype(int), report


def make_preprocessor():
    """Preprocessing dopasowywany WYŁĄCZNIE na danych treningowych (brak wycieku)."""
    return ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scale', StandardScaler()),
        ]), NUM_COLS),
        ('cat', Pipeline([
            ('imputer', SimpleImputer(strategy='most_frequent')),
            ('onehot', OneHotEncoder(handle_unknown='ignore')),
        ]), CAT_COLS),
    ])


def make_models():
    """Pięć różnych algorytmów klasyfikacji (wymóg: minimum 5)."""
    return {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=7),
        'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
        'SVM': SVC(C=1, kernel='rbf', probability=True, random_state=42),
    }


def evaluate(X_train, X_test, y_train, y_test):
    """Walidacja krzyżowa 5-fold + ocena na wspólnym zbiorze testowym."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {'accuracy': 'accuracy', 'precision': 'precision',
               'recall': 'recall', 'f1': 'f1'}
    pre = make_preprocessor()

    val_rows, test_rows = [], []
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for name, clf in make_models().items():
        pipe = Pipeline([('preprocess', pre), ('classifier', clf)])

        # --- walidacja krzyżowa na treningu
        scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring,
                                return_train_score=True)
        val_rows.append({
            'model': name,
            **{f'cv_{m}': float(np.mean(scores[f'test_{m}'])) for m in scoring},
            'cv_f1_std': float(np.std(scores['test_f1'])),
            'train_f1': float(np.mean(scores['train_f1'])),
        })

        # --- finalne dopasowanie i test (bez dalszego strojenia)
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        test_rows.append({
            'model': name,
            'accuracy': accuracy_score(y_test, pred),
            'precision': precision_score(y_test, pred, zero_division=0),
            'recall': recall_score(y_test, pred, zero_division=0),
            'f1': f1_score(y_test, pred, zero_division=0),
        })

        fname = name.replace(' ', '_')
        (RESULTS_DIR / f'report_{fname}.txt').write_text(
            classification_report(y_test, pred, target_names=[LABELS[0], LABELS[1]],
                                  zero_division=0), encoding='utf-8')

        ConfusionMatrixDisplay.from_predictions(
            y_test, pred, display_labels=[LABELS[0], LABELS[1]],
            cmap='Blues', values_format='d')
        plt.title(f'Macierz pomyłek — {name}')
        plt.tight_layout()
        plt.savefig(RESULTS_DIR / f'confusion_{fname}.png')
        plt.close()

        # pipeline zapisany dla etapu 3 (wybór i zapis modelu końcowego)
        dump({'pipeline': pipe, 'name': name, 'features': FEATURES,
              'classes': [int(c) for c in pipe.classes_]},
             MODELS_DIR / f'{fname}.joblib')
        print(f'  {name}: CV F1={val_rows[-1]["cv_f1"]:.4f}  '
              f'test F1={test_rows[-1]["f1"]:.4f}')

    val_df = pd.DataFrame(val_rows).sort_values('cv_f1', ascending=False)
    test_df = pd.DataFrame(test_rows)
    val_df.to_csv(RESULTS_DIR / 'validation_results.csv', index=False)
    test_df.to_csv(RESULTS_DIR / 'test_results.csv', index=False)

    test_df.set_index('model')[['accuracy', 'precision', 'recall', 'f1']].plot.bar(
        rot=20, ylim=(0, 1), title='Porównanie modeli na zbiorze testowym')
    plt.ylabel('Wynik')
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'model_comparison.png')
    plt.close()

    return val_df, test_df


def main():
    RESULTS_DIR.mkdir(exist_ok=True)
    X, y, report = load_clean()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)
    print(f'Podział: trening {len(X_train)} / test {len(X_test)}, '
          f'random_state=42, stratify=y')
    print(f'Udział klas (train): {y_train.value_counts(normalize=True).round(3).to_dict()}')

    val_df, test_df = evaluate(X_train, X_test, y_train, y_test)

    print('\nWalidacja 5-fold (posortowane po F1):')
    print(val_df.to_string(index=False))
    print('\nTest (ocena końcowa, bez strojenia):')
    print(test_df.to_string(index=False))
    print(f'\nNajlepszy wg walidacji: {val_df.iloc[0]["model"]}')
    print(f'Pipeline zapisane w {MODELS_DIR}/ — wybór modelu robi etap 3.')

    from config import dump_json
    dump_json(RESULTS_DIR / 'metadata.json', {
        **report,
        'train': len(X_train),
        'test': len(X_test),
        'best_by_cv': str(val_df.iloc[0]['model']),
        'features': FEATURES,
        'random_state': 42,
    })


if __name__ == '__main__':
    main()
