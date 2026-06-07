import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.applications import MobileNetV2
import numpy as np
from pathlib import Path
from typing import Dict
import logging

logger = logging.getLogger(__name__)

class PneumoniaDetector:
    def __init__(self, model_path: str = None):
        self.model = None
        self.img_height = 224
        self.img_width = 224
        # Cargamos el modelo solo si la ruta existe para evitar errores de arranque
        if model_path and Path(model_path).exists():
            self.load_model(model_path)

    def load_model(self, path: str):
        """Carga el modelo de forma segura y registra el evento"""
        self.model = keras.models.load_model(path)
        logger.info(f"Modelo cargado correctamente desde {path}")

    def predict(self, img_array: np.ndarray) -> Dict:
        """Realiza la inferencia y devuelve un diccionario estructurado"""
        if self.model is None: 
            raise ValueError("Error crítico: El modelo no está cargado en memoria.")
        
        # Realizamos la predicción silenciosa (sin barras de carga en consola)
        prediction = self.model.predict(img_array, verbose=0)[0][0]
        p_prob = float(prediction)
        n_prob = float(1 - p_prob)
        
        return {
            'predicted_class': 'PNEUMONIA' if p_prob > 0.5 else 'NORMAL',
            'confidence': max(p_prob, n_prob),
            'probabilities': {'NORMAL': n_prob, 'PNEUMONIA': p_prob},
            'is_pneumonia': p_prob > 0.5,
            'message': "Detección realizada con éxito.",
            'position_note': "Análisis basado en vista frontal de tórax (PA/AP)."
        }

    def get_last_conv_layer_name(self) -> str:
        """Busca dinámicamente la capa necesaria para el Heatmap"""
        # Este bucle sustituye a las 20 líneas de código manual anterior
        for layer in reversed(self.model.layers):
            # Si el modelo es funcional (tiene sub-bloques)
            if 'mobilenet' in layer.name.lower() and hasattr(layer, 'layers'):
                for sublayer in reversed(layer.layers):
                    if isinstance(sublayer, layers.Conv2D): 
                        return sublayer.name
            # Si el modelo es una lista simple de capas
            if isinstance(layer, layers.Conv2D):
                return layer.name
        return "Conv_1" # Valor por defecto seguro para MobileNetV2