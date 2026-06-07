import cv2
import numpy as np
from PIL import Image
import io
import tensorflow as tf

class ImageProcessor:
    @staticmethod
    def validate_image(file_content: bytes, max_size: int = 5242880) -> bool:
        """Valida tamaño y formato de imagen"""
        if len(file_content) > max_size:
            raise ValueError("La imagen es demasiado grande (máximo 5MB).")
        try:
            img = Image.open(io.BytesIO(file_content))
            img.verify()
            return True
        except Exception:
            raise ValueError("El archivo no es una imagen válida o está corrupto.")

    @staticmethod
    def is_valid_xray(img_array: np.ndarray) -> tuple[bool, str]:
        """
        🛡️ SISTEMA DE VALIDACIÓN MULTI-CAPA PARA DETECTAR NO-RADIOGRAFÍAS
        
        Una radiografía de tórax REAL tiene características únicas:
        1. Escala de grises (no color)
        2. Alto contraste (huesos blancos, pulmones negros)
        3. Simetría bilateral
        4. Distribución específica de intensidades
        """
        img = img_array[0]  # Quitar dimensión de batch
        
        # ========== CAPA 1: FILTRO DE COLOR ==========
        # Las radiografías son PURAMENTE grises. Si hay color, rechazar.
        # Calculamos la desviación estándar entre canales RGB
        channel_std = np.mean(np.std(img, axis=-1))
        
        if channel_std > 0.02:  # Umbral estricto
            return False, "❌ Imagen rechazada: Detectados canales de color. Las radiografías son en escala de grises."
        
        # ========== CAPA 2: CONTRASTE ESTRUCTURAL ==========
        # Las radiografías tienen ALTO contraste debido a huesos/aire
        # Un perro, selfie o paisaje tiene contraste más uniforme
        brightness_std = np.std(img)
        
        if brightness_std < 0.15:  # Si es muy plano
            return False, "❌ Imagen rechazada: Contraste insuficiente. No se detecta estructura ósea/pulmonar."
        
        # ========== CAPA 3: DISTRIBUCIÓN DE INTENSIDADES ==========
        # Las radiografías tienen un patrón bimodal:
        # - Picos en zonas oscuras (pulmones llenos de aire)
        # - Picos en zonas claras (huesos, corazón)
        histogram = np.histogram(img, bins=256, range=(0, 1))[0]
        histogram_normalized = histogram / histogram.sum()
        
        # Calcular entropía (desorden de la distribución)
        # Radiografías: alta entropía (muchas intensidades diferentes)
        # Fotos normales: baja entropía (intensidades concentradas)
        entropy = -np.sum(histogram_normalized * np.log2(histogram_normalized + 1e-10))
        
        if entropy < 6.0:  # Umbral empírico
            return False, "❌ Imagen rechazada: Distribución de intensidades no compatible con radiografía médica."
        
        # ========== CAPA 4: DETECCIÓN DE BORDES (ESTRUCTURA) ==========
        # Las radiografías tienen bordes muy definidos (costillas, diafragma)
        gray = (img * 255).astype(np.uint8)
        edges = cv2.Canny(gray[:,:,0], 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        
        # Debe tener suficiente estructura anatómica
        if edge_density < 0.05 or edge_density > 0.30:
            return False, "❌ Imagen rechazada: Densidad de bordes no compatible con anatomía torácica."
        
        # ========== CAPA 5: SIMETRÍA BILATERAL ==========
        # Los pulmones tienen simetría aproximada izquierda-derecha
        left_half = img[:, :img.shape[1]//2]
        right_half = np.fliplr(img[:, img.shape[1]//2:])
        
        # Calcular similitud entre mitades
        if left_half.shape == right_half.shape:
            symmetry_score = np.corrcoef(left_half.flatten(), right_half.flatten())[0, 1]
            
            if symmetry_score < 0.3:  # Muy asimétrico
                return False, "❌ Imagen rechazada: No se detecta simetría bilateral esperada en tórax."
        
        # ========== CAPA 6: RANGO DINÁMICO ==========
        # Las radiografías usan TODO el rango de intensidades
        min_val, max_val = np.min(img), np.max(img)
        dynamic_range = max_val - min_val
        
        if dynamic_range < 0.5:  # Rango muy limitado
            return False, "❌ Imagen rechazada: Rango dinámico insuficiente para ser radiografía."
        
        # ========== TODAS LAS VALIDACIONES PASADAS ==========
        return True, "✅ Validación exitosa: Imagen compatible con radiografía de tórax."

    @staticmethod
    def preprocess_for_model(image_bytes: bytes, target_size=(224, 224), validate_xray=False) -> np.ndarray:
        """
        Preprocesa la imagen con mejora de contraste CLAHE.
        
        Args:
            validate_xray: Si es True, valida que sea una radiografía ANTES de procesar
        """
        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        img_array = np.array(img)
        
        # Mejora de contraste con CLAHE (Contrast Limited Adaptive Histogram Equalization)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        img_array = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2RGB)
        
        # Resize
        img_resized = cv2.resize(img_array, target_size, interpolation=cv2.INTER_AREA)
        
        # Normalizar
        img_normalized = img_resized.astype(np.float32) / 255.0
        
        # Añadir dimensión de batch
        img_batch = np.expand_dims(img_normalized, axis=0)
        
        # Validar si es radiografía (opcional)
        if validate_xray:
            is_valid, msg = ImageProcessor.is_valid_xray(img_batch)
            if not is_valid:
                raise ValueError(msg)
        
        return img_batch

    @staticmethod
    def create_gradcam_heatmap(img_array, model, last_conv_layer_name):
        """Genera el mapa de calor Grad-CAM"""
        # Buscar el modelo base (MobileNetV2)
        base_layer = None
        for layer in model.layers:
            if 'mobilenet' in layer.name.lower():
                base_layer = layer
                break
        
        if base_layer:
            # Crear modelo desde base_layer input hasta conv layer + output
            grad_model = tf.keras.models.Model(
                [base_layer.input],
                [base_layer.get_layer(last_conv_layer_name).output, base_layer.output]
            )
        else:
            # Fallback: usar el modelo completo
            grad_model = tf.keras.models.Model(
                [model.inputs],
                [model.get_layer(last_conv_layer_name).output, model.output]
            )

        with tf.GradientTape() as tape:
            conv_outputs, predictions = grad_model(img_array)
            loss = predictions[:, 0]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        
        heatmap = conv_outputs[0] @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-10)
        
        return heatmap.numpy()

    @staticmethod
    def overlay_heatmap_on_image(original_image_bytes, heatmap, alpha=0.4):
        """Superpone el heatmap Grad-CAM sobre la imagen original"""
        img = Image.open(io.BytesIO(original_image_bytes)).convert('RGB')
        img_array = np.array(img)
        
        # Resize heatmap
        heatmap_resized = cv2.resize(heatmap, (img_array.shape[1], img_array.shape[0]))
        
        # Aplicar colormap (Jet: azul=bajo, rojo=alto)
        heatmap_colored = cv2.applyColorMap(
            np.uint8(255 * heatmap_resized), 
            cv2.COLORMAP_JET
        )
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        
        # Superponer
        superimposed = cv2.addWeighted(img_array, 1 - alpha, heatmap_colored, alpha, 0)
        
        # Convertir a bytes
        img_result = Image.fromarray(superimposed)
        img_bytes = io.BytesIO()
        img_result.save(img_bytes, format='PNG')
        img_bytes.seek(0)
        
        return img_bytes.getvalue()