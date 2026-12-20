from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from config import FEATURES, RANGES, LABELS
from database import init_db, save_prediction, history

st.set_page_config(page_title='Klasyfikacja kandydatów',page_icon='📋')
st.title('System wspomagający analizę kandydatów')
st.caption('Projekt edukacyjny. Wynik to prognoza historycznej decyzji rekrutacyjnej (0/1), prezentowana jako spełnienie lub niespełnienie wymagań — nie jest to obiektywna ocena wartości osoby ani automatyczna decyzja rekrutacyjna.')
model_file = Path(__file__).resolve().parent / 'model.joblib'

if not model_file.exists():
    st.error('Brak model.joblib. Pobierz CSV i uruchom: python train.py')
    st.stop()
try:
    bundle=joblib.load(model_file)
    init_db()
except Exception as exc:
    st.error(f'Nie udało się uruchomić aplikacji: {exc}')
    st.stop()
with st.form('candidate'):
    education=st.selectbox(
        'Wykształcenie',
        options=[1,2,3,4],
        format_func=lambda x:{
            1:'Licencjat (typ 1)',
            2:'Licencjat (typ 2)',
            3:'Magister',
            4:'Doktorat'
        }[x]
    )
    experience=st.number_input('Doświadczenie zawodowe (lata)',0,15,3,step=1)
    companies=st.number_input('Liczba poprzednich pracodawców',1,5,2,step=1)
    interview=st.number_input('Wynik rozmowy kwalifikacyjnej (0–100)',0,100,50,step=1)
    skills=st.number_input('Wynik testu umiejętności (0–100)',0,100,50,step=1)
    strategy=st.selectbox(
        'Strategia rekrutacyjna',
        options=[1,2,3],
        format_func=lambda x:{
            1:'Agresywna',
            2:'Umiarkowana',
            3:'Konserwatywna'
        }[x]
    )
    submit=st.form_submit_button('Oblicz prognozę')
if submit:
    values=dict(zip(FEATURES,[education,experience,companies,interview,skills,strategy]))
    errors=[f'{key}: wartość poza zakresem' for key,v in values.items() if not (RANGES[key][0]<=v<=RANGES[key][1])]
    if errors:
        st.error('; '.join(errors))
    else:
        try:
            frame=pd.DataFrame([values],columns=bundle['features'])
            pred=int(bundle['pipeline'].predict(frame)[0])
            proba=bundle['pipeline'].predict_proba(frame)[0]
            classes=list(bundle['pipeline'].classes_)
            probability=float(proba[classes.index(pred)])
            st.success(f'Przewidywana klasa: {LABELS[pred]}')
            st.metric('Prawdopodobieństwo przewidywanej klasy',f'{probability:.1%}')
            st.info('Model może się mylić. Wynik nie powinien służyć do automatycznego odrzucania kandydatów.')
            try:
                save_prediction(values,bundle['name'],LABELS[pred],probability)
                st.caption('Predykcja została zapisana w bazie.')
            except Exception as exc:
                st.error(f'Predykcja wykonana, ale zapis do bazy się nie powiódł: {exc}')
        except Exception as exc:
            st.error(f'Błąd predykcji: {exc}')
st.subheader('Historia ostatnich predykcji')
try:
    st.dataframe(pd.DataFrame(history()),use_container_width=True)
except Exception as exc:
    st.error(f'Nie można odczytać historii: {exc}')
