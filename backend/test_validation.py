"""
🧪 SCRIPT DE TESTING - VALIDACIÓN ANTI-FRAUDE

Este script prueba el sistema de validación para asegurar que:
✅ Acepta radiografías reales
❌ Rechaza fotos de perros, selfies, paisajes, etc.

Uso:
    python test_validation.py --image path/to/image.jpg
"""

import sys
import cv2
import numpy as np
from pathlib import Path
from PIL import Image
import argparse

# Añadir app al path
sys.path.append(str(Path(__file__).parent))

from app.utils.image_processing_v2 import ImageProcessor


def load_and_test_image(image_path: str):
    """Carga una imagen y ejecuta todas las validaciones"""
    
    print("\n" + "="*70)
    print(f"🔍 TESTING VALIDACIÓN ANTI-FRAUDE")
    print("="*70)
    print(f"📁 Imagen: {image_path}\n")
    
    try:
        # Leer imagen
        with open(image_path, 'rb') as f:
            image_bytes = f.read()
        
        # Validar formato
        print("1️⃣  Validando formato de imagen...")
        try:
            ImageProcessor.validate_image(image_bytes)
            print("   ✅ Formato válido\n")
        except ValueError as e:
            print(f"   ❌ {e}\n")
            return
        
        # Preprocesar
        print("2️⃣  Preprocesando imagen...")
        img_array = ImageProcessor.preprocess_for_model(image_bytes)
        print(f"   ✅ Shape: {img_array.shape}\n")
        
        # Extraer imagen para análisis
        img = img_array[0]
        
        # ========== EJECUTAR TODAS LAS VALIDACIONES ==========
        
        print("3️⃣  EJECUTANDO VALIDACIONES MULTI-CAPA:")
        print("-"*70)
        
        all_passed = True
        
        # CAPA 1: Color
        print("\n📊 CAPA 1: Detección de Color")
        channel_std = np.mean(np.std(img, axis=-1))
        print(f"   Desviación de canales: {channel_std:.6f}")
        print(f"   Umbral: 0.02")
        if channel_std > 0.02:
            print("   ❌ RECHAZADO: Detectado color (no es escala de grises)")
            all_passed = False
        else:
            print("   ✅ PASADO: Imagen en escala de grises")
        
        # CAPA 2: Contraste
        print("\n📊 CAPA 2: Análisis de Contraste")
        brightness_std = np.std(img)
        print(f"   Desviación de brillo: {brightness_std:.4f}")
        print(f"   Umbral mínimo: 0.15")
        if brightness_std < 0.15:
            print("   ❌ RECHAZADO: Contraste insuficiente")
            all_passed = False
        else:
            print("   ✅ PASADO: Contraste adecuado")
        
        # CAPA 3: Distribución de intensidades (Entropía)
        print("\n📊 CAPA 3: Distribución de Intensidades")
        histogram = np.histogram(img, bins=256, range=(0, 1))[0]
        histogram_normalized = histogram / histogram.sum()
        entropy = -np.sum(histogram_normalized * np.log2(histogram_normalized + 1e-10))
        print(f"   Entropía: {entropy:.4f}")
        print(f"   Umbral mínimo: 6.0")
        if entropy < 6.0:
            print("   ❌ RECHAZADO: Distribución no compatible con radiografía")
            all_passed = False
        else:
            print("   ✅ PASADO: Distribución compatible")
        
        # CAPA 4: Densidad de bordes
        print("\n📊 CAPA 4: Detección de Estructura Anatómica")
        gray = (img * 255).astype(np.uint8)
        edges = cv2.Canny(gray[:,:,0], 50, 150)
        edge_density = np.sum(edges > 0) / edges.size
        print(f"   Densidad de bordes: {edge_density:.4f}")
        print(f"   Rango aceptable: 0.05 - 0.30")
        if edge_density < 0.05 or edge_density > 0.30:
            print("   ❌ RECHAZADO: Densidad de bordes fuera de rango")
            all_passed = False
        else:
            print("   ✅ PASADO: Estructura anatómica detectada")
        
        # CAPA 5: Simetría bilateral
        print("\n📊 CAPA 5: Simetría Bilateral (Pulmones)")
        left_half = img[:, :img.shape[1]//2]
        right_half = np.fliplr(img[:, img.shape[1]//2:])
        if left_half.shape == right_half.shape:
            symmetry_score = np.corrcoef(left_half.flatten(), right_half.flatten())[0, 1]
            print(f"   Score de simetría: {symmetry_score:.4f}")
            print(f"   Umbral mínimo: 0.3")
            if symmetry_score < 0.3:
                print("   ❌ RECHAZADO: Simetría insuficiente")
                all_passed = False
            else:
                print("   ✅ PASADO: Simetría bilateral detectada")
        
        # CAPA 6: Rango dinámico
        print("\n📊 CAPA 6: Rango Dinámico")
        min_val, max_val = np.min(img), np.max(img)
        dynamic_range = max_val - min_val
        print(f"   Rango dinámico: {dynamic_range:.4f}")
        print(f"   Umbral mínimo: 0.5")
        if dynamic_range < 0.5:
            print("   ❌ RECHAZADO: Rango dinámico insuficiente")
            all_passed = False
        else:
            print("   ✅ PASADO: Rango dinámico adecuado")
        
        # ========== RESULTADO FINAL ==========
        print("\n" + "="*70)
        
        # Ejecutar validación oficial
        is_valid, message = ImageProcessor.is_valid_xray(img_array)
        
        if is_valid:
            print("✅ RESULTADO: IMAGEN ACEPTADA")
            print(f"   {message}")
        else:
            print("❌ RESULTADO: IMAGEN RECHAZADA")
            print(f"   {message}")
        
        print("="*70 + "\n")
        
        return is_valid
        
    except Exception as e:
        print(f"\n💥 ERROR: {e}\n")
        return False


def main():
    parser = argparse.ArgumentParser(description='Test de validación anti-fraude')
    parser.add_argument('--image', '-i', type=str, required=True,
                       help='Ruta a la imagen a validar')
    
    args = parser.parse_args()
    
    if not Path(args.image).exists():
        print(f"❌ Error: El archivo {args.image} no existe")
        return
    
    result = load_and_test_image(args.image)
    
    # Exit code
    sys.exit(0 if result else 1)


if __name__ == "__main__":
    main()