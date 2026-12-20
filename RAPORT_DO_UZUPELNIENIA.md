# Raport projektu: System AI wspomagający klasyfikację kandydatów

## 1. Cel i dane
Celem projektu jest porównanie pięciu klasyfikatorów przewidujących etykietę `HiringDecision` oraz udostępnienie demonstracyjnej aplikacji Streamlit z zapisem wyników w SQLite. Dane: Rabie El Kharoua, *Predicting Hiring Decisions in Recruitment Data*, Kaggle, https://www.kaggle.com/datasets/rabieelkharoua/predicting-hiring-decisions-in-recruitment-data (CC BY 4.0). Zbiór syntetyczny: 1500 obserwacji, 10 cech i target.

Wybrane cechy: `EducationLevel` (kategoria 1–4), `ExperienceYears` (lata 0–15), `PreviousCompanies` (liczba 1–5), `InterviewScore` (punkty 0–100), `SkillScore` (punkty 0–100), `RecruitmentStrategy` (kategoria 1–3). Target `HiringDecision`: 0 lub 1. Pozostałe zmienne pominięto, aby ograniczyć liczbę pól i nie wykorzystywać cech demograficznych.

## 2. Analiza Pandas
Po uruchomieniu skryptu wstaw faktyczną liczbę rekordów, braków, duplikatów i rozkład klas z konsoli i `results/class_counts.csv`. Dołącz `results/classes.png`, histogramy i `results/correlations.png`. Opisz interpretację każdego wykresu. Czyszczenie: usuwanie duplikatów, brakujących lub nieprawidłowych etykiet, kontrola zakresów i imputacja brakujących cech wewnątrz Pipeline.

## 3. Metoda
Podział 80/20 ze stratyfikacją i `random_state=42`. Wspólna 5-krotna walidacja na treningu, bez przecieku preprocessingu. Modele: regresja logistyczna (liniowa, interpretowalna), KNN (lokalne podobieństwo, wymaga skalowania), drzewo decyzyjne (reguły, ryzyko przeuczenia), las losowy (ensemble, mniej interpretowalny), SVM (granica decyzyjna, wymaga skalowania). Podaj parametry z `train.py`.

## 4. Wyniki i interpretacja
Wklej `results/validation_results.csv` i `results/test_results.csv` po treningu. Wstaw pięć plików `confusion_*.png` oraz `model_comparison.png`. Opisz FP (fałszywa prognoza „spełnia wymagania") i FN (pominięcie kandydata faktycznie spełniającego wymagania), F1, różnice trening/walidacja i potencjalne przeuczenie. **Nie wpisuj wyników przed faktycznym treningiem.**

## 5. Wybór modelu
Model wybrano według najwyższego średniego F1 w walidacji. Po treningu wpisz jego nazwę, wyniki i ograniczenia; test służy wyłącznie ocenie końcowej. `model.joblib` zawiera preprocessing, model, cechy i klasy; skrypt sprawdza zgodność predykcji po ponownym odczycie.

## 6. Aplikacja i baza
Streamlit udostępnia formularz sześciu cech, kontrolę zakresów, prognozę i prawdopodobieństwo klasy przewidzianej. SQLite zapisuje oryginalne wartości formularza, model, etykietę, prawdopodobieństwo 0–1 i czas UTC; historia jest dostępna po ponownym uruchomieniu.

## 7. Testy
Uzupełnij tabelę dla T01–T07: oczekiwany rezultat, faktyczny rezultat, status i zrzut ekranu. Nie oznaczaj testów jako zaliczonych bez wykonania.

## 8. Wnioski
Omów rzeczywiste wyniki pięciu algorytmów i rodzaje błędów. Dane syntetyczne nie gwarantują generalizacji. Prognoza decyzji historycznej nie jest równoznaczna z obiektywną oceną kwalifikacji. Nie należy stosować aplikacji do rzeczywistych decyzji kadrowych.

## 9. Rzeczywiste wyniki eksperymentu (20.12.2026)
Zbiór: 1500 rekordów, 1035 klasy 0 i 465 klasy 1; brak braków i duplikatów. Podział: 1200/300. Wybrany w walidacji model: Logistic Regression (średni F1 = 0.7712).

### Wyniki na zbiorze testowym

| model               |   accuracy |   precision |   recall |     f1 |
|:--------------------|-----------:|------------:|---------:|-------:|
| Logistic Regression |     0.8667 |      0.8193 |   0.7312 | 0.7727 |
| KNN                 |     0.8567 |      0.8289 |   0.6774 | 0.7456 |
| Decision Tree       |     0.8467 |      0.8852 |   0.5806 | 0.7013 |
| Random Forest       |     0.8667 |      0.8272 |   0.7204 | 0.7701 |
| SVM                 |     0.8733 |      0.8571 |   0.7097 | 0.7765 |

SVM uzyskał najwyższe testowe Accuracy i F1, lecz model wybrano wcześniej na podstawie walidacji, bez wykorzystania testu do selekcji. Random Forest osiągnął F1 treningowe 0.9787 przy walidacyjnym 0.7648, co sugeruje przeuczenie. Logistic Regression: F1 treningowe 0.7780, walidacyjne 0.7712, co świadczy o mniejszej luce generalizacyjnej.

### Wyniki testów technicznych
Dwa automatyczne testy SQLite zaliczone. Dodatkowo wykonano predykcję z zapisanego modelu i odczyt zapisanego rekordu z SQLite. Testy interfejsu T01–T07 wymagają jeszcze manualnej weryfikacji i zrzutów ekranu.
