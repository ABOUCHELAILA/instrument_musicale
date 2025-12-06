# webapp/app_simple.py - Interface de test minimale
import streamlit as st
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
import numpy as np
from PIL import Image
import json
import os

# Configuration
st.set_page_config(page_title="Test Instrument Classifier", layout="centered")

# Titre
st.title("🎵 Test: Classificateur d'Instruments")
st.markdown("---")

# Vérifier si le modèle existe
MODEL_PATH = "models/test_model.h5"
CLASSES_PATH = "classes.json"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Modèle non trouvé !")
    st.info("Veuillez d'abord exécuter: python src/train_simple.py")
    
    if st.button("🔧 Créer un modèle de démonstration"):
        # Créer un modèle simple pour le test
        @st.cache_resource
        def create_demo_model():
            model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(150, 150, 3)),
                tf.keras.layers.Flatten(),
                tf.keras.layers.Dense(3, activation='softmax')
            ])
            model.compile(optimizer='adam', loss='categorical_crossentropy')
            return model
        
        demo_model = create_demo_model()
        demo_model.save(MODEL_PATH)
        
        # Créer un fichier de classes de démo
        demo_classes = {"0": "guitar", "1": "piano", "2": "violin"}
        with open(CLASSES_PATH, 'w') as f:
            json.dump(demo_classes, f)
        
        st.success("✅ Modèle de démonstration créé !")
        st.rerun()

else:
    # Charger le modèle
    @st.cache_resource
    def load_my_model():
        return load_model(MODEL_PATH)
    
    model = load_my_model()
    
    # Charger les classes
    @st.cache_data
    def load_class_names():
        with open(CLASSES_PATH, 'r') as f:
            class_dict = json.load(f)
        return {int(k): v for k, v in class_dict.items()}
    
    class_names = load_class_names()
    
    st.success(f"✅ Modèle chargé: {len(class_names)} classes")

# Interface utilisateur
st.subheader("📤 Testez avec vos propres images")

uploaded_file = st.file_uploader(
    "Choisissez une image d'instrument...",
    type=['jpg', 'jpeg', 'png']
)

col1, col2 = st.columns(2)

with col1:
    if uploaded_file is not None:
        # Afficher l'image
        img = Image.open(uploaded_file)
        st.image(img, caption="Votre image", use_column_width=True)
        
        # Bouton de test
        if st.button("🔍 Tester cette image", type="primary"):
            with st.spinner("Analyse en cours..."):
                try:
                    # Prétraiter l'image
                    img_resized = img.resize((150, 150))
                    img_array = image.img_to_array(img_resized)
                    img_array = img_array / 255.0
                    img_array = np.expand_dims(img_array, axis=0)
                    
                    # Prédiction
                    predictions = model.predict(img_array, verbose=0)
                    predicted_class = np.argmax(predictions[0])
                    confidence = predictions[0][predicted_class] * 100
                    
                    # Affichage des résultats
                    with col2:
                        st.success("## 🎯 Résultats")
                        
                        # Emojis selon l'instrument
                        emoji_dict = {
                            "guitar": "🎸",
                            "piano": "🎹",
                            "violin": "🎻",
                            "drums": "🥁",
                            "trumpet": "🎺"
                        }
                        
                        instrument = class_names[predicted_class]
                        emoji = emoji_dict.get(instrument, "🎵")
                        
                        # Affichage principal
                        st.metric(
                            label="Instrument détecté",
                            value=f"{emoji} {instrument.upper()}",
                            delta=f"{confidence:.1f}%"
                        )
                        
                        # Graphique de confiance
                        st.progress(int(min(confidence, 100)))
                        
                        # Toutes les prédictions
                        st.subheader("📊 Toutes les prédictions:")
                        for i, (class_idx, class_name) in enumerate(class_names.items()):
                            conf = predictions[0][class_idx] * 100
                            st.write(f"**{class_name}**: {conf:.1f}%")
                            st.progress(int(min(conf, 100)), text=f"{conf:.1f}%")
                
                except Exception as e:
                    st.error(f"Erreur: {str(e)}")

with col2:
    if uploaded_file is None:
        st.info("## ℹ️ Instructions")
        st.write("""
        1. **Téléchargez** une photo de:
           - Guitare
           - Piano
           - Violon
           
        2. **Cliquez** sur 'Tester cette image'
        
        3. **Obtenez** la prédiction
        
        ⚠️ **Note:** Ceci est un modèle de test entraîné sur très peu d'images.
        """)
        
        # Afficher les images de test disponibles
        st.subheader("📁 Images de test disponibles:")
        test_images_path = "../data/raw/"
        if os.path.exists(test_images_path):
            for instrument in os.listdir(test_images_path):
                instrument_path = os.path.join(test_images_path, instrument)
                if os.path.isdir(instrument_path):
                    images = [f for f in os.listdir(instrument_path) if f.endswith(('.jpg', '.png'))]
                    if images:
                        st.write(f"**{instrument.capitalize()}**: {len(images)} images")

# Footer
st.markdown("---")
st.caption("Projet de test - Classification d'instruments de musique")

# Bouton pour réentraîner
if st.button("🔄 Réentraîner le modèle"):
    st.info("Exécutez: python src/train_simple.py")