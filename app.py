"""Etap 4 — aplikacja Streamlit: formularz → predykcja → zapis do bazy.

Uruchomienie: streamlit run app.py
"""
from pathlib import Path

import pandas as pd
import streamlit as st

from config import FEATURES, LABELS, RANGES, load_model
from database import history, init_db, save_prediction

st.set_page_config(page_title='Klasyfikacja kandydatów', page_icon='📋')

# --- kontrolki formularza: kontrolka -> zakres z config.RANGES
CONTROLS = {
    'EducationLevel': dict(options=[1, 2, 3, 4],
                           format_func=lambda x: {1: 'Licencjat (typ 1)', 2: 'Licencjat (typ 2)',
                                                  3: 'Magister', 4: 'Doktorat'}[x]),
    'ExperienceYears': dict(min_value=0, max_value=15, value=3, step=1),
    'PreviousCompanies': dict(min_value=1, max_value=5, value=2, step=1),
    'InterviewScore': dict(min_value=0, max_value=100, value=50, step=1),
    'SkillScore': dict(min_value=0, max_value=100, value=50, step=1),
    'RecruitmentStrategy': dict(options=[1, 2, 3],
                                format_func=lambda x: {1: 'Agresywna', 2: 'Umiarkowana',
                                                       3: 'Konserwatywna'}[x]),
}
TITLES = {
    'EducationLevel': 'Wykształcenie',
    'ExperienceYears': 'Doświadczenie zawodowe (lata)',
    'PreviousCompanies': 'Liczba poprzednich pracodawców',
    'InterviewScore': 'Wynik rozmowy kwalifikacyjnej (0–100)',
    'SkillScore': 'Wynik testu umiejętności (0–100)',
    'RecruitmentStrategy': 'Strategia rekrutacyjna',
}


def validate(values):
    """Sprawdź typy i zakresy wszystkich cech. Zwraca listę błędów."""
    errors = []
    for key, value in values.items():
        low, high = RANGES[key]
        if value is None:
            errors.append(f'{TITLES[key]}: pole wymagane')
        elif not (low <= value <= high):
            errors.append(f'{TITLES[key]}: wartość {value} poza zakresem {low}–{high}')
    return errors


@st.cache_resource
def get_model():
    """Wczytaj model raz na sesję (bez ponownego treningu)."""
    return load_model()


st.title('System wspomagający analizę kandydatów')
st.caption('Projekt edukacyjny. Wynik to prognoza historycznej decyzji rekrutacyjnej (0/1), '
           'prezentowana jako spełnienie lub niespełnienie wymagań — nie jest to obiektywna '
           'ocena wartości osoby ani automatyczna decyzja rekrutacyjna.')

try:
    bundle = get_model()
    init_db()
except Exception as exc:
    st.error(f'Aplikacja nie mogła się uruchomić: {exc}')
    st.stop()

def render_input(key, title, spec):
    """Wybierz kontrolkę zależnie od typu cechy: lista kategorii albo pole liczbowe."""
    if 'options' in spec:
        return st.selectbox(title, options=spec['options'], format_func=spec['format_func'])
    return st.number_input(title, min_value=spec['min_value'], max_value=spec['max_value'],
                           value=spec['value'], step=spec['step'])


with st.form('candidate'):
    values = {key: render_input(key, TITLES[key], CONTROLS[key]) for key in FEATURES}
    submitted = st.form_submit_button('Oblicz prognozę')

if submitted:
    errors = validate(values)
    if errors:
        st.error('Dane nieprawidłowe:\n\n- ' + '\n- '.join(errors))
    else:
        try:
            frame = pd.DataFrame([values], columns=bundle['features'])
            pipeline = bundle['pipeline']
            pred = int(pipeline.predict(frame)[0])
            classes = list(pipeline.classes_)
            probability = float(pipeline.predict_proba(frame)[0][classes.index(pred)])

            st.success(f'Przewidywana klasa: {LABELS[pred]}')
            st.metric('Prawdopodobieństwo przewidywanej klasy', f'{probability:.1%}')
            st.info('Model może się mylić. Wyniku nie wolno używać do automatycznego '
                    'odrzucania kandydatów.')

            try:
                save_prediction(values, bundle['name'], LABELS[pred], probability)
                st.caption('Predykcja została zapisana w bazie.')
            except Exception as exc:
                st.error(f'Predykcja wykonana, ale zapis do bazy się nie powiódł: {exc}')
        except Exception as exc:
            st.error(f'Błąd predykcji: {exc}')

st.subheader('Historia ostatnich predykcji')
try:
    st.dataframe(pd.DataFrame(history()), use_container_width=True)
except Exception as exc:
    st.error(f'Nie można odczytać historii: {exc}')
