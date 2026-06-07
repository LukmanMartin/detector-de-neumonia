"""
Script para entrenar el modelo de detección de neumonía
Dataset: Chest X-Ray Images (Pneumonia) de Kaggle
https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

Estructura esperada del dataset:
chest_xray/
  train/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/

INSTRUCCIONES DE USO:
1. Descargar dataset de Kaggle: kaggle datasets download -d paultimothymooney/chest-xray-pneumonia
2. Extraer en la carpeta data/
3. Ejecutar: python train_model.py
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TF warnings

import sys
from pathlib import Path
import tensorflow as tf
from tensorflow import keras
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# Añadir app al path
sys.path.append(str(Path(__file__).parent.parent))

from app.ml.model import PneumoniaDetector


class ModelTrainer:
    """Entrenador del modelo con métricas profesionales"""
    
    def __init__(self, data_dir: str = "data/chest_xray"):
        self.data_dir = Path(data_dir)
        self.img_height = 224
        self.img_width = 224
        self.batch_size = 32
        self.detector = PneumoniaDetector()
        
    def load_data(self):
        """Carga datasets usando ImageDataGenerator con augmentation"""
        print("📂 Loading datasets...")
        
        # Training data con augmentation agresivo
        train_datagen = keras.preprocessing.image.ImageDataGenerator(
            rescale=1./255,
            rotation_range=15,
            width_shift_range=0.1,
            height_shift_range=0.1,
            shear_range=0.1,
            zoom_range=0.1,
            horizontal_flip=True,
            fill_mode='nearest'
        )
        
        # Validation y test solo con rescale
        val_test_datagen = keras.preprocessing.image.ImageDataGenerator(rescale=1./255)
        
        # Cargar datasets
        self.train_ds = train_datagen.flow_from_directory(
            self.data_dir / 'train',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=True
        )
        
        self.val_ds = val_test_datagen.flow_from_directory(
            self.data_dir / 'val',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        self.test_ds = val_test_datagen.flow_from_directory(
            self.data_dir / 'test',
            target_size=(self.img_height, self.img_width),
            batch_size=self.batch_size,
            class_mode='binary',
            shuffle=False
        )
        
        print(f"✅ Train samples: {self.train_ds.samples}")
        print(f"✅ Validation samples: {self.val_ds.samples}")
        print(f"✅ Test samples: {self.test_ds.samples}")
        print(f"   Class mapping: {self.train_ds.class_indices}")
        
    def train(self, epochs: int = 15):
        """Entrena el modelo con callbacks profesionales"""
        print("\n🚀 Building model...")
        self.detector.build_model(trainable_layers=30)
        
        # Callbacks
        callbacks = [
            keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=5,
                restore_best_weights=True,
                verbose=1
            ),
            keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.5,
                patience=3,
                min_lr=1e-7,
                verbose=1
            ),
            keras.callbacks.ModelCheckpoint(
                'models/best_model.keras',
                monitor='val_auc',
                mode='max',
                save_best_only=True,
                verbose=1
            )
        ]
        
        print(f"\n🎯 Training for {epochs} epochs...")
        history = self.detector.model.fit(
            self.train_ds,
            validation_data=self.val_ds,
            epochs=epochs,
            callbacks=callbacks,
            verbose=1
        )
        
        return history
    
    def evaluate(self):
        """Evalúa modelo con métricas profesionales"""
        print("\n📊 Evaluating model on test set...")
        
        # Evaluación básica
        results = self.detector.model.evaluate(self.test_ds, verbose=0)
        metrics = dict(zip(self.detector.model.metrics_names, results))
        
        print("\n🎯 Test Metrics:")
        print(f"   Accuracy:  {metrics['accuracy']:.4f}")
        print(f"   Precision: {metrics['precision']:.4f}")
        print(f"   Recall:    {metrics['recall']:.4f}")
        print(f"   AUC:       {metrics['auc']:.4f}")
        
        # Calcular F1-Score
        precision = metrics['precision']
        recall = metrics['recall']
        f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        print(f"   F1-Score:  {f1_score:.4f}")
        
        # Predicciones para confusion matrix
        self.test_ds.reset()
        predictions = self.detector.model.predict(self.test_ds, verbose=0)
        y_pred = (predictions > 0.5).astype(int).flatten()
        y_true = self.test_ds.classes
        
        # Classification Report
        print("\n📈 Classification Report:")
        print(classification_report(
            y_true, y_pred, 
            target_names=['NORMAL', 'PNEUMONIA'],
            digits=4
        ))
        
        # Confusion Matrix
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['NORMAL', 'PNEUMONIA'],
                   yticklabels=['NORMAL', 'PNEUMONIA'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('models/confusion_matrix.png', dpi=150, bbox_inches='tight')
        print("   Confusion matrix saved to models/confusion_matrix.png")
        
        return metrics, f1_score
    
    def save_final_model(self):
        """Guarda modelo final"""
        print("\n💾 Saving final model...")
        self.detector.save_model('models/pneumonia_detector.keras')
        print("   ✅ Model saved to models/pneumonia_detector.keras")


def main():
    """Pipeline completo de entrenamiento"""
    print("=" * 60)
    print("🏥 PNEUMONIA DETECTION MODEL TRAINING")
    print("=" * 60)
    
    # Verificar dataset
    data_path = Path("data/chest_xray")
    if not data_path.exists():
        print("\n❌ ERROR: Dataset not found!")
        print("   Please download from Kaggle:")
        print("   kaggle datasets download -d paultimothymooney/chest-xray-pneumonia")
        print(f"   And extract to: {data_path.absolute()}")
        return
    
    # Entrenar
    trainer = ModelTrainer()
    trainer.load_data()
    history = trainer.train(epochs=15)
    metrics, f1 = trainer.evaluate()
    trainer.save_final_model()
    
    print("\n" + "=" * 60)
    print("✨ TRAINING COMPLETED!")
    print("=" * 60)
    print(f"📊 Final Metrics:")
    print(f"   Accuracy:  {metrics['accuracy']:.2%}")
    print(f"   Precision: {metrics['precision']:.2%}")
    print(f"   Recall:    {metrics['recall']:.2%}")
    print(f"   F1-Score:  {f1:.2%}")
    print(f"   AUC:       {metrics['auc']:.4f}")
    print("\n💡 Next steps:")
    print("   1. Review confusion_matrix.png")
    print("   2. Test with: python test_model.py")
    print("   3. Deploy backend to Render")
    print("=" * 60)


if __name__ == "__main__":
    main()
