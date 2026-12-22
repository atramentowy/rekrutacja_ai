# System AI wspomagający klasyfikację kandydatów

Projekt edukacyjny: 5 etapów (Pandas → trening 5 klasyfikatorów → wybór modelu → aplikacja Streamlit → baza SQLite).

## Dane

Rabie El Kharoua, *Predicting Hiring Decisions in Recruitment Data*, Kaggle:
https://www.kaggle.com/datasets/rabieelkharoua/predicting-hiring-decisions-in-recruitment-data

Zbiór syntetyczny, 1500 rekordów, licencja CC BY 4.0. Plik `data/recruitment.csv`. Model przewiduje historyczną etykietę 0/1, prezentowaną jako „spełnia / nie spełnia wymagań”. Dane wyłącznie demonstracyjne - nie do podejmowania rzeczywistych decyzji rekrutacyjnych.

## Uruchomienie

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

python etap1_analiza.py      # analiza i wykresy -> results/
python etap2_trening.py      # trening 5 modeli -> results/
python etap3_wybor.py        # wybór modelu -> model.joblib

streamlit run app.py         # aplikacja: http://localhost:8501
```

Kolejność: 2 przed 3, aplikacja wymaga `model.joblib`. Testy: `python -m unittest discover -s tests -v` oraz `python tests/testy_t01_t07.py`.

## Zastosowanie modelu

`model.joblib` to gotowy pipeline (preprocessing + Logistic Regression) - aplikacja wczytuje go bez treningu, pobiera `predict()` i `predict_proba()`, wynik pokazuje na ekranie i zapisuje do `predictions.sqlite3`.

## Użyte technologie i biblioteki

| Warstwa | Technologia |
|---|---|
| Język | Python 3.14 |
| Analiza danych | pandas 2.3.3, NumPy 2.5.5 |
| Uczenie maszynowe | scikit-learn 1.10.0 (Pipeline, ColumnTransformer, LogisticRegression, KNeighborsClassifier, DecisionTreeClassifier, RandomForestClassifier, SVC, StratifiedKFold) |
| Wizualizacja | matplotlib 3.11.2 |
| Zapis i odczyt modelu | joblib 1.6.0 |
| Aplikacja webowa | Streamlit 1.50.0 |
| Baza danych | SQLite (sqlite3 - biblioteka standardowa) |
| Testy | unittest (biblioteka standardowa), skrypt tests/testy_t01_t07.py |
| Raporty .docx | python-docx (tylko do generowania dokumentacji) |

Wszystkie biblioteki zapisane w `requirements.txt` z pinami wersji.

## Dokumentacja

Pełna dokumentacja w `docs/` (raporty w formacie .docx):

- `docs/raport-czesc-1.docx` - etap 1: źródło danych, analiza, czyszczenie, podział
- `docs/raport-czesc-2.docx` - etapy 2–3: trening, porównanie, wybór i zapis modelu
- `docs/raport-czesc-3.docx` - etapy 4–5: aplikacja, baza, testy T01–T07, zrzuty ekranu

Wymagania zadania: `docs/wymagania-projektu.docx`. Szczegóły techniczne i metody w raportach.

## Ograniczenia

Dane syntetyczne, etykieta to historyczna decyzja rekrutacyjna, klasy niezrównoważone (69/31), brak kalibracji prawdopodobieństw. System nie służy do automatycznego zatrudniania ani odrzucania osób.
