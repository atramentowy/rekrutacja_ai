# System AI wspomagający klasyfikację kandydatów

**Status:** kompletny kod projektu, wymagający pobrania oryginalnego CSV oraz wykonania treningu. Nie dołączono wymyślonych danych ani fikcyjnych wyników.

## Źródło danych
Rabie El Kharoua, *Predicting Hiring Decisions in Recruitment Data*, Kaggle: https://www.kaggle.com/datasets/rabieelkharoua/predicting-hiring-decisions-in-recruitment-data

Zbiór syntetyczny, 1500 rekordów, 10 cech i binarna etykieta `HiringDecision` (0 = nie spełnia wymagań, 1 = spełnia wymagań), licencja CC BY 4.0. Dane służą wyłącznie demonstracji metod uczenia maszynowego. Projekt nie może być wykorzystywany do podejmowania rzeczywistych decyzji rekrutacyjnych.

**Ważna różnica względem początkowego pomysłu:** ten konkretny zbiór nie zawiera liczby projektów. W aplikacji używamy tylko sześciu cech rzeczywiście dostępnych w zbiorze: `EducationLevel`, `ExperienceYears`, `PreviousCompanies`, `InterviewScore`, `SkillScore`, `RecruitmentStrategy`. Nie dopisujemy fikcyjnych kolumn. Model przewiduje historyczną etykietę rekrutacyjną 0/1, którą prezentujemy jako „spełnia / nie spełnia wymagań”. Nie jest to obiektywna ocena kwalifikacji kandydata.

## Uruchomienie
1. Zainstaluj Python 3.11 lub 3.12.
2. W katalogu projektu wykonaj `python -m venv .venv` i aktywuj środowisko.
3. `pip install -r requirements.txt`
4. Pobierz oryginalny CSV z podanej strony Kaggle, umieść go jako `data/recruitment.csv`. Sprawdź, czy nazwy kolumn odpowiadają poniższym. Jeśli plik ma inny schemat, nie zmieniaj go w ciemno: dostosuj mapowanie do faktycznej struktury.
5. `python train.py` – analiza, wykresy, walidacja pięciu modeli, porównanie, wybór, test, zapis `model.joblib`.
6. `streamlit run app.py` – aplikacja z formularzem i bazą SQLite.
7. `python -m unittest discover -s tests -v` – testy bazy danych.

## Zastosowane metody
- 80/20 podział stratyfikowany, `random_state=42`.
- `SimpleImputer` + `StandardScaler` dla numerycznych; `SimpleImputer` + `OneHotEncoder` dla kategorii, wszystko wewnątrz `Pipeline`.
- Pięć algorytmów: Logistic Regression, KNN, Decision Tree, Random Forest, SVM.
- Wspólne pięciokrotne `StratifiedKFold` na treningu; wybór modelu po średnim `F1` klasy pozytywnej.
- Końcowa ocena wszystkich pięciu modeli na odłożonym teście: Accuracy, Precision, Recall, F1, raporty klas i macierze pomyłek.
- SQLite: `id`, `created_at` (UTC), `input_data` (JSON), `model_name`, `prediction`, `probability`.

## Pliki wynikowe
Po uruchomieniu `train.py` powstają `model.joblib`, `results/validation_results.csv`, `results/test_results.csv`, `results/class_counts.csv`, `results/metadata.json`, wykresy i pięć macierzy pomyłek. Dopiero wtedy można wpisać prawdziwe wyniki do raportu.

## Ryzyka i ograniczenia
- Dane syntetyczne nie potwierdzają skuteczności na rzeczywistych kandydatach.
- Etykieta oznacza decyzję rekrutacyjną, nie obiektywne kwalifikacje.
- Nie użyto wieku ani płci, ale pozostałe cechy mogą być pośrednio skorelowane z cechami chronionymi.
- Model może odtwarzać uprzedzenia danych, a prawdopodobieństwa mogą wymagać kalibracji.
- System jest demonstracją akademicką, nie narzędziem do automatycznego zatrudniania lub odrzucania osób.

## Testy manualne T01–T07
T01: uruchom aplikację z modelem; T02: wprowadź prawidłowe dane; T03: sprawdź wymagane pola/typy; T04: sprawdź zakresy; T05: sprawdź zapis SQLite; T06: uruchom aplikację ponownie i sprawdź historię; T07: tymczasowo zmień nazwę pliku modelu lub ustaw bazę w niedostępnej lokalizacji i sprawdź komunikat. Zapisz rzeczywiste rezultaty w raporcie, nie oznaczaj nieprzeprowadzonych testów jako zaliczonych.
