"""Analiza, walidacja krzyzowa, porownanie i zapis modelu. Uruchom z oryginalnym CSV Kaggle."""
from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate, cross_val_predict
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from config import FEATURES, TARGET, RANGES

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data' / 'recruitment.csv'
OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)
if not DATA.exists():
    raise SystemExit('Brak data/recruitment.csv. Pobierz oryginalny CSV z Kaggle zgodnie z README.')
df = pd.read_csv(DATA)
print('HEAD:\n', df.head().to_string())
print('SHAPE:', df.shape, '\nDTYPES:\n', df.dtypes.to_string())
print('DESCRIBE:\n', df.describe(include='all').to_string())
print('MISSING:\n', df.isna().sum().to_string())
print('DUPLICATES:', df.duplicated().sum())
print('CLASSES:\n', df[TARGET].value_counts(dropna=False).to_string() if TARGET in df else 'Brak target')
required = FEATURES + [TARGET]
missing_cols = set(required) - set(df.columns)
if missing_cols:
    raise ValueError(f'Brak kolumn: {sorted(missing_cols)}; dostępne: {list(df.columns)}')
before = len(df)
df = df.drop_duplicates().copy()
for col in required:
    df[col] = pd.to_numeric(df[col], errors='coerce')
df = df.dropna(subset=[TARGET])
df = df[df[TARGET].isin([0, 1])]
for col, (low, high) in RANGES.items():
    invalid = df[col].notna() & ~df[col].between(low, high)
    print(f'{col}: invalid={invalid.sum()}')
    df.loc[invalid, col] = np.nan
if len(df) < 30 or df[TARGET].value_counts().min() < 5:
    raise ValueError('Za malo danych lub obserwacji klasy do walidacji 5-fold.')
print(f'Wiersze przed/po czyszczeniu: {before}/{len(df)}')
print('Braki po kontroli zakresow:\n', df[FEATURES].isna().sum().to_string())
class_counts = df[TARGET].value_counts().sort_index()
class_counts.to_csv(OUT / 'class_counts.csv', header=['count'])
class_counts.plot.bar(title='Rozkład klas: 0 = nie spełnia wymagań, 1 = spełnia wymagania')
plt.xlabel('Klasa'); plt.ylabel('Liczba kandydatów'); plt.tight_layout(); plt.savefig(OUT / 'classes.png'); plt.close()
for col in ['ExperienceYears', 'InterviewScore', 'SkillScore']:
    df[col].hist(bins=15)
    plt.title(f'Rozkład cechy {col}'); plt.xlabel(col); plt.ylabel('Liczba obserwacji')
    plt.tight_layout(); plt.savefig(OUT / f'hist_{col}.png'); plt.close()
correlations = df[required].corr(numeric_only=True)
plt.imshow(correlations, vmin=-1, vmax=1, cmap='coolwarm'); plt.colorbar()
plt.xticks(range(len(required)), required, rotation=90); plt.yticks(range(len(required)), required)
plt.title('Korelacje zmiennych numerycznych'); plt.tight_layout(); plt.savefig(OUT / 'correlations.png'); plt.close()
X, y = df[FEATURES], df[TARGET].astype(int)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
print('TRAIN/TEST:', len(X_train), len(X_test), 'udzial klas:', y_train.value_counts(normalize=True).to_dict(), y_test.value_counts(normalize=True).to_dict())
num = ['ExperienceYears', 'PreviousCompanies', 'InterviewScore', 'SkillScore']
cat = ['EducationLevel', 'RecruitmentStrategy']
pre = ColumnTransformer([
    ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num),
    ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat)
])
models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=7),
    'Decision Tree': DecisionTreeClassifier(max_depth=6, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42),
    'SVM': SVC(C=1, kernel='rbf', probability=True, random_state=42),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for name, clf in models.items():
    pipe = Pipeline([('preprocess', pre), ('classifier', clf)])
    scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring={'accuracy':'accuracy','precision':'precision','recall':'recall','f1':'f1'}, return_train_score=True)
    rows.append({'model':name, **{f'cv_{metric}':float(np.mean(scores['test_'+metric])) for metric in ['accuracy','precision','recall','f1']}, 'cv_f1_std':float(np.std(scores['test_f1'])), 'train_f1':float(np.mean(scores['train_f1']))})
cv_df = pd.DataFrame(rows).sort_values('cv_f1', ascending=False)
cv_df.to_csv(OUT / 'validation_results.csv', index=False)
best_name = str(cv_df.iloc[0]['model'])
print('Wybrany model wg CV F1:', best_name)
test_rows = []
for name, clf in models.items():
    pipe = Pipeline([('preprocess', pre), ('classifier', clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    test_rows.append({'model':name, 'accuracy':accuracy_score(y_test,pred), 'precision':precision_score(y_test,pred,zero_division=0), 'recall':recall_score(y_test,pred,zero_division=0), 'f1':f1_score(y_test,pred,zero_division=0)})
    (OUT / f'report_{name.replace(" ", "_")}.txt').write_text(classification_report(y_test,pred,zero_division=0), encoding='utf-8')
    ConfusionMatrixDisplay.from_predictions(y_test,pred,display_labels=['Nie spełnia','Spełnia'],cmap='Blues',values_format='d')
    plt.title(name); plt.tight_layout(); plt.savefig(OUT / f'confusion_{name.replace(" ", "_")}.png'); plt.close()
    if name == best_name:
        joblib.dump({'pipeline':pipe,'name':name,'features':FEATURES,'classes':list(map(int,pipe.classes_))},ROOT / 'model.joblib')
        loaded = joblib.load(ROOT / 'model.joblib')
        assert np.array_equal(pipe.predict(X_test), loaded['pipeline'].predict(X_test))
test_df = pd.DataFrame(test_rows)
test_df.to_csv(OUT / 'test_results.csv', index=False)
test_df.set_index('model')[['accuracy','precision','recall','f1']].plot.bar(rot=20,ylim=(0,1),title='Porównanie modeli na zbiorze testowym')
plt.ylabel('Wynik'); plt.tight_layout(); plt.savefig(OUT / 'model_comparison.png'); plt.close()
(ROOT / 'results' / 'metadata.json').write_text(json.dumps({'source':'Kaggle / rabieelkharoua / predicting-hiring-decisions-in-recruitment-data','n_original':before,'n_clean':len(df),'train':len(X_train),'test':len(X_test),'best_model':best_name,'features':FEATURES,'random_state':42},indent=2,ensure_ascii=False),encoding='utf-8')
print('\nWALIDACJA:\n',cv_df.to_string(index=False),'\nTEST:\n',test_df.to_string(index=False))
