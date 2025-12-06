# run_test.py - Tout exécuter d'un coup
import os
import subprocess
import sys

def check_structure():
    print("🔍 Vérification de la structure...")
    
    required = [
        'data/raw',
        'src',
        'webapp'
    ]
    
    for folder in required:
        if not os.path.exists(folder):
            os.makedirs(folder, exist_ok=True)
            print(f"✅ Créé: {folder}")
        else:
            print(f"✓ {folder} existe déjà")
    
    # Créer sous-dossiers webapp
    os.makedirs('webapp/models', exist_ok=True)

def check_images():
    print("\n📸 Vérification des images...")
    
    data_path = 'data/raw'
    if os.path.exists(data_path):
        instruments = os.listdir(data_path)
        if instruments:
            print(f"✅ Instruments trouvés: {instruments}")
            for inst in instruments:
                inst_path = os.path.join(data_path, inst)
                if os.path.isdir(inst_path):
                    images = [f for f in os.listdir(inst_path) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
                    print(f"  - {inst}: {len(images)} images")
            return True
        else:
            print("❌ Aucune image trouvée dans data/raw/")
            return False
    else:
        print("❌ Dossier data/raw/ n'existe pas")
        return False

def main():
    print("=" * 50)
    print("🎵 TEST SIMPLE - CLASSIFICATION D'INSTRUMENTS")
    print("=" * 50)
    
    # 1. Vérifier structure
    check_structure()
    
    # 2. Vérifier images
    if not check_images():
        print("\n📥 Téléchargement d'images de test...")
        try:
            import create_test_dataset
            create_test_dataset.download_images()
        except:
            print("❌ Impossible de télécharger les images automatiquement")
            print("⚠️ Veuillez ajouter manuellement des images dans data/raw/")
            print("Structure attendue:")
            print("  data/raw/guitar/")
            print("  data/raw/piano/")
            print("  data/raw/violin/")
            return
    
    # 3. Vérifier les dépendances
    print("\n📦 Vérification des dépendances...")
    try:
        import tensorflow
        import streamlit
        print("✅ TensorFlow et Streamlit sont installés")
    except ImportError:
        print("❌ Dépendances manquantes. Installation...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "tensorflow", "streamlit", "pillow"])
    
    # 4. Entraîner le modèle
    print("\n🧠 Entraînement du modèle...")
    try:
        import src.train_simple
        print("✅ Entraînement réussi!")
    except Exception as e:
        print(f"❌ Erreur lors de l'entraînement: {e}")
        print("Exécution du script d'entraînement...")
        os.system("python src/train_simple.py")
    
    # 5. Lancer l'interface web
    print("\n🌐 Lancement de l'interface web...")
    print("L'application Streamlit va s'ouvrir dans votre navigateur.")
    print("Si elle ne s'ouvre pas automatiquement, allez sur:")
    print("  👉 http://localhost:8501")
    print("\nPour arrêter: Ctrl+C dans ce terminal")
    print("=" * 50)
    
    os.system("streamlit run webapp/app_simple.py")

if __name__ == "__main__":
    main()