# src/train_simple.py - VERSION CORRIGÉE
import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping
import os
import json
import numpy as np
import shutil
from sklearn.model_selection import train_test_split

print("🎵 Début de l'entraînement simplifié...")

# 1. Vérifier les données
data_dir = 'data/raw'

print(f"📂 Recherche des données dans: {os.path.abspath(data_dir)}")

if not os.path.exists(data_dir):
    print(f"❌ ERREUR: Le dossier '{data_dir}' n'existe pas!")
    exit(1)

# Lister les classes
classes = [d for d in os.listdir(data_dir) 
           if os.path.isdir(os.path.join(data_dir, d))]
print(f"Classes trouvées: {classes}")

# Compter les images
print("\n📊 Images disponibles:")
for cls in classes:
    cls_path = os.path.join(data_dir, cls)
    images = [f for f in os.listdir(cls_path) 
              if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    print(f"  - {cls}: {len(images)} images")

print(f"\n✅ Total: {sum(len([f for f in os.listdir(os.path.join(data_dir, cls)) if f.lower().endswith(('.jpg', '.png', '.jpeg'))]) for cls in classes)} images")

# 2. Créer un modèle simple
model = models.Sequential([
    layers.Input(shape=(150, 150, 3)),
    layers.Conv2D(16, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D(2, 2),
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(classes), activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✅ Modèle créé avec succès")

# 3. Préparer les données - CORRECTION ICI
# Avec peu d'images, on utilise une méthode différente
datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    validation_split=0.2  # Réduit à 20% pour avoir au moins 1 image
)

# Flow depuis le dossier
train_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(150, 150),
    batch_size=2,  # Petit batch pour petit dataset
    class_mode='categorical',
    subset='training',
    seed=42  # Seed fixe pour reproductibilité
)

val_generator = datagen.flow_from_directory(
    data_dir,
    target_size=(150, 150),
    batch_size=2,
    class_mode='categorical',
    subset='validation',
    seed=42
)

print(f"✅ Images d'entraînement: {train_generator.samples}")
print(f"✅ Images de validation: {val_generator.samples}")

# Si pas d'images de validation, on utilise toutes pour l'entraînement
if val_generator.samples == 0:
    print("⚠️  Aucune image de validation, on utilise toutes pour l'entraînement")
    train_generator = datagen.flow_from_directory(
        data_dir,
        target_size=(150, 150),
        batch_size=2,
        class_mode='categorical',
        shuffle=True,
        seed=42
    )
    val_generator = None

# 4. Sauvegarder les noms de classes - CORRECTION ICI
class_indices = train_generator.class_indices
class_names = {v: k for k, v in class_indices.items()}

# Créer le dossier webapp s'il n'existe pas
os.makedirs('webapp', exist_ok=True)
os.makedirs('webapp/models', exist_ok=True)

# Sauvegarder les classes
classes_file = 'webapp/classes.json'
with open(classes_file, 'w', encoding='utf-8') as f:
    json.dump(class_names, f, indent=4, ensure_ascii=False)

print(f"📝 Classes enregistrées dans: {classes_file}")
print(f"   {class_names}")

# 5. Entraîner avec EarlyStopping
print(f"\n🚀 Début de l'entraînement...")

if val_generator and val_generator.samples > 0:
    history = model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // train_generator.batch_size),
        validation_data=val_generator,
        validation_steps=max(1, val_generator.samples // val_generator.batch_size),
        epochs=15,  # Plus d'époques mais avec EarlyStopping
        callbacks=[EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)],
        verbose=1
    )
else:
    history = model.fit(
        train_generator,
        steps_per_epoch=max(1, train_generator.samples // train_generator.batch_size),
        epochs=10,
        verbose=1
    )

# 6. Sauvegarder le modèle
model_path = 'webapp/models/test_model.h5'
model.save(model_path)
print(f"💾 Modèle sauvegardé dans: {model_path}")

# 7. Évaluer si possible
if val_generator and val_generator.samples > 0:
    print("\n📊 Évaluation sur les données de validation:")
    loss, accuracy = model.evaluate(val_generator)
    print(f"  - Loss: {loss:.4f}")
    print(f"  - Accuracy: {accuracy*100:.2f}%")

# 8. Tester avec une image
print("\n🧪 Test rapide...")
if train_generator.filepaths:
    test_image_path = train_generator.filepaths[0]
    print(f"Test sur: {os.path.basename(test_image_path)}")

    img = tf.keras.preprocessing.image.load_img(
        test_image_path, 
        target_size=(150, 150)
    )
    img_array = tf.keras.preprocessing.image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = tf.expand_dims(img_array, 0)

    prediction = model.predict(img_array, verbose=0)
    predicted_class = np.argmax(prediction[0])
    confidence = prediction[0][predicted_class] * 100
    
    # Trouver le nom de la classe
    predicted_class_name = class_names[predicted_class]

    print(f"Prédiction: {predicted_class_name}")
    print(f"Confiance: {confidence:.2f}%")
    
    # Afficher toutes les prédictions
    print("\n📈 Toutes les prédictions:")
    for class_idx, class_name in class_names.items():
        conf = prediction[0][class_idx] * 100
        print(f"  {class_name}: {conf:.2f}%")

print("\n" + "="*50)
print("🎉 ENTRAÎNEMENT TERMINÉ AVEC SUCCÈS !")
print("="*50)
print("\n🚀 Pour lancer l'interface web:")
print("   streamlit run webapp/app_simple.py")
print("\n📁 Fichiers créés:")
print(f"   - {model_path}")
print(f"   - {classes_file}")