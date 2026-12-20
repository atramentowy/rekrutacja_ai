"""Etap 1.2 — wczytanie i eksploracyjna analiza danych (Pandas).

Uruchomienie: python etap1_analiza.py
Wymaga: data/recruitment.csv (pobrane z Kaggle, patrz README)
Wyjście: statystyki na konsoli + wykresy PNG w katalogu results/
"""
from pathlib import Path
import sys

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from config import TARGET

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'recruitment.csv'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

if not DATA.exists():
    raise SystemExit(f'Brak {DATA}. Pobierz CSV z Kaggle zgodnie z README.')

# ---------------------------------------------------------------- 1. Wczytanie
df = pd.read_csv(DATA)

print('=' * 70)
print('1. WCZYTANIE')
print('=' * 70)
print(f'Plik: {DATA.name}')
print(f'\nhead():\n{df.head().to_string()}')
print(f'\nshape: {df.shape}  (wierszy x kolumn)')
print(f'\ndtypes:\n{df.dtypes.to_string()}')
print(f'\ninfo():')
df.info()

# ------------------------------------------- 2. Analiza ilościowa i jakościowa
print('\n' + '=' * 70)
print('2. ANALIZA')
print('=' * 70)

print('\ndescribe() — statystyki opisowe:')
print(df.describe(include='all').to_string())

print(f'\nvalue_counts() — rozkład {TARGET}:')
counts = df[TARGET].value_counts().sort_index()
shares = df[TARGET].value_counts(normalize=True).sort_index()
for cls in counts.index:
    print(f'  {cls}: {counts[cls]} ({shares[cls]:.1%})')
print(f'Niezrównoważenie: {counts.max() / counts.min():.2f}:1')

print(f'\nisna().sum() — braki w kolumnach:')
missing = df.isna().sum()
print(missing[missing > 0].to_string() if missing.any() else '  brak braków (0)')

print(f'\nduplicated() — duplikaty: {df.duplicated().sum()}')

num_cols = df.select_dtypes('number').columns
print(f'\nkorelacje (zmienne numeryczne):')
print(df[num_cols].corr().round(2).to_string())

# ------------------------------------------------------------- 3. Wizualizacja
print('\n' + '=' * 70)
print('3. WIZUALIZACJA')
print('=' * 70)


def save(fig, name):
    """Zapisz wykres i zamknij figurę."""
    path = OUT / name
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print(f'  zapisano results/{name}')


# 3.1 Rozkład klas
fig, ax = plt.subplots()
counts.plot.bar(ax=ax, color=['#4C72B0', '#55A868'])
ax.set_title(f'Rozkład klas: 0 = nie spełnia wymagań, 1 = spełnia wymagań\n'
             f'(0: {counts.get(0, 0)}, 1: {counts.get(1, 0)})')
ax.set_xlabel('Klasa')
ax.set_ylabel('Liczba obserwacji')
ax.tick_params(axis='x', rotation=0)
save(fig, 'eda_classes.png')
print('  interpretacja: klasy niezrównoważone 2.23:1 (69% / 31%) — '
      'główną miarą jakości będzie F1 klasy pozytywnej, nie Accuracy.')

# 3.2 Histogramy cech numerycznych
hist_cols = ['ExperienceYears', 'PreviousCompanies', 'InterviewScore', 'SkillScore']
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
for ax, col in zip(axes.flat, hist_cols):
    df[col].hist(bins=15, ax=ax, color='#4C72B0', edgecolor='white')
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel('Liczba obserwacji')
fig.suptitle('Rozkłady cech numerycznych', fontsize=13)
fig.tight_layout()
save(fig, 'eda_histograms.png')
print('  interpretacja: ExperienceYears i PreviousCompanies rozłożone równomiernie '
      '(0-15, 1-5); InterviewScore i SkillScore blisko rozkładu jednostajnego w 0-100; '
      'brak skrajnych koncentracji.')

# 3.3 Wykresy pudełkowe
fig, ax = plt.subplots(figsize=(10, 5))
df[hist_cols].boxplot(ax=ax)
ax.set_title('Wykresy pudełkowe cech numerycznych')
ax.set_ylabel('Wartość')
save(fig, 'eda_boxplot.png')
print('  interpretacja: wartości mieszczą się w zakresach deklarowanych w config.RANGES, '
      'brak odstających poza wąsami; różne skale cech (0-15 vs 0-100) — '
      'potrzeba skalowania StandardScaler dla KNN i SVM.')

# 3.4 Macierz korelacji
corr = df[num_cols].corr()
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(corr, vmin=-1, vmax=1, cmap='coolwarm')
fig.colorbar(im, ax=ax, label='korelacja Pearsona')
ax.set_xticks(range(len(num_cols)), num_cols, rotation=90)
ax.set_yticks(range(len(num_cols)), num_cols)
ax.set_title('Macierz korelacji zmiennych numerycznych')
save(fig, 'eda_correlations.png')
print('  interpretacja: cechy wzajemnie słabo skorelowane (max |r| < 0.1) — brak '
      'koliniowości. Najsilniejsze powiązanie z targetem: RecruitmentStrategy '
      '(-0.48), EducationLevel (0.24), SkillScore (0.20).')

print('\nGotowe. Wykresy: results/eda_*.png')
