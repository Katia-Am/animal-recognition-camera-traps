"""Streamlit demo for the LBP + Stacking animal classifier.
Run from repository root: streamlit run app/app.py
"""
from pathlib import Path
import joblib
import numpy as np
import streamlit as st
from PIL import Image
from skimage.feature import local_binary_pattern

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / 'results' / 'models' / 'stacking_lbp.joblib'

st.set_page_config(page_title='Animal Species Recognition', page_icon='🐾', layout='centered')
st.title('🐾 Animal Species Recognition')
st.write('Téléversez une image pour obtenir une prédiction parmi les 10 catégories du projet.')
st.caption('Prototype expérimental basé sur les caractéristiques LBP et le modèle Stacking.')

@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)

def extract_lbp(image):
    gray = image.convert('L').resize((128, 128))
    arr = np.asarray(gray)
    radius = 1
    points = 8 * radius
    lbp = local_binary_pattern(arr, points, radius, method='uniform')
    hist, _ = np.histogram(lbp.ravel(), bins=np.arange(0, points + 3), range=(0, points + 2))
    hist = hist.astype('float32')
    hist /= (hist.sum() + 1e-7)
    return hist.reshape(1, -1)

model = load_model()
if model is None:
    st.warning('Modèle absent. Exécutez d’abord : python ensemble/train_ensembles.py')
else:
    uploaded = st.file_uploader('Choisir une image', type=['jpg', 'jpeg', 'png'])
    if uploaded:
        image = Image.open(uploaded).convert('RGB')
        st.image(image, caption='Image importée', use_container_width=True)
        if st.button('Analyser l’image', type='primary'):
            features = extract_lbp(image)
            prediction = model.predict(features)[0]
            st.success(f'Classe prédite : **{prediction}**')
            if hasattr(model, 'predict_proba'):
                probs = model.predict_proba(features)[0]
                st.metric('Score du modèle', f'{float(np.max(probs)) * 100:.1f} %')
                st.caption('Score indicatif du classifieur, non calibré : il ne constitue pas une certitude.')
                st.bar_chart({str(c): float(p) for c, p in zip(model.classes_, probs)})
            if prediction == 'empty':
                st.info('Le modèle estime que l’image ne contient pas d’animal appartenant aux classes étudiées.')

