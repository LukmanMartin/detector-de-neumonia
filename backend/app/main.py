from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, JSONResponse
from pydantic import BaseModel
from typing import Optional, Dict
import logging
import io
import base64
from pathlib import Path
from datetime import datetime

# Importaciones de módulos
from app.config import settings
from app.ml.model import PneumoniaDetector
from app.utils.image_processing import ImageProcessor  # Versión mejorada
from app.utils.pdf_generator import ReportGenerator

# ==================== CONFIGURACIÓN ====================
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ==================== INICIALIZACIÓN ====================
app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    description=settings.API_DESCRIPTION
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción: settings.cors_origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Modelo global
detector = PneumoniaDetector()
model_loaded = False


# ==================== MODELOS PYDANTIC ====================
class PredictionResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: Dict[str, float]
    is_pneumonia: bool
    message: str
    validation_passed: bool
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str
    uptime: str


# ==================== STARTUP ====================
@app.on_event("startup")
async def startup_event():
    """Carga el modelo al iniciar la aplicación"""
    global model_loaded
    try:
        model_path = Path(settings.MODEL_PATH)
        
        if model_path.exists():
            detector.load_model(str(model_path))
            model_loaded = True
            logger.info(f"✅ SISTEMA OPERATIVO: Modelo cargado desde {model_path}")
        else:
            logger.warning(f"⚠️  Modelo no encontrado en {model_path}")
            logger.warning("   El sistema funcionará en modo limitado")
            model_loaded = False
            
    except Exception as e:
        logger.error(f"❌ ERROR CRÍTICO al cargar modelo: {e}")
        model_loaded = False


# ==================== ENDPOINTS ====================

@app.get("/", response_model=HealthResponse)
async def root():
    """Health check básico"""
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "version": settings.API_VERSION,
        "uptime": "Sistema activo"
    }


@app.get("/health")
async def health_check():
    """Health check detallado"""
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_path": settings.MODEL_PATH,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/api/predict", response_model=PredictionResponse)
async def predict_pneumonia(file: UploadFile = File(...)):
    """
    🔍 PREDICCIÓN CON VALIDACIÓN MULTI-CAPA
    
    Valida que la imagen sea una radiografía ANTES de hacer la predicción.
    Esto previene que fotos de perros, selfies, etc. sean clasificadas.
    """
    if not model_loaded:
        raise HTTPException(
            status_code=503,
            detail="Modelo no cargado. Contacte al administrador."
        )
    
    # Validar extensión
    file_ext = file.filename.split('.')[-1].lower()
    if file_ext not in settings.allowed_extensions_list:
        raise HTTPException(
            status_code=400,
            detail=f"Formato inválido. Permitidos: {', '.join(settings.allowed_extensions_list)}"
        )
    
    try:
        # Leer contenido
        contents = await file.read()
        
        # Validar formato de imagen
        ImageProcessor.validate_image(contents, settings.MAX_IMAGE_SIZE)
        
        # Preprocesar imagen
        img_array = ImageProcessor.preprocess_for_model(
            contents,
            target_size=(settings.IMG_HEIGHT, settings.IMG_WIDTH),
            validate_xray=False  # Validaremos manualmente después
        )
        
        # ========== VALIDACIÓN CRÍTICA: ¿ES REALMENTE UNA RADIOGRAFÍA? ==========
        is_valid_xray, validation_message = ImageProcessor.is_valid_xray(img_array)
        
        if not is_valid_xray:
            logger.warning(f"❌ Intento de fraude detectado: {validation_message}")
            return PredictionResponse(
                predicted_class="RECHAZADO",
                confidence=0.0,
                probabilities={"NORMAL": 0.0, "PNEUMONIA": 0.0},
                is_pneumonia=False,
                message=validation_message,
                validation_passed=False,
                timestamp=datetime.now().isoformat()
            )
        
        # ========== PREDICCIÓN (solo si pasó validación) ==========
        logger.info("✅ Validación de radiografía exitosa. Ejecutando predicción...")
        result = detector.predict(img_array)
        
        # Añadir campos extra
        result['validation_passed'] = True
        result['timestamp'] = datetime.now().isoformat()
        
        # Mensaje interpretativo mejorado
        confidence = result['confidence']
        if result['is_pneumonia']:
            if confidence > 0.90:
                result['message'] = f"🔴 Alta probabilidad de neumonía ({confidence:.1%}). Se recomienda consulta médica inmediata."
            elif confidence > 0.70:
                result['message'] = f"🟡 Probabilidad moderada de neumonía ({confidence:.1%}). Se recomienda revisión médica."
            else:
                result['message'] = f"⚪ Signos leves de neumonía detectados ({confidence:.1%}). Recomendable evaluación profesional."
        else:
            if confidence > 0.90:
                result['message'] = f"🟢 Radiografía aparentemente normal ({confidence:.1%})."
            elif confidence > 0.70:
                result['message'] = f"🟢 Probablemente normal ({confidence:.1%}). Seguimiento de rutina recomendado."
            else:
                result['message'] = f"⚪ Clasificación incierta ({confidence:.1%}). Se recomienda revisión profesional."
        
        logger.info(f"📊 Predicción: {result['predicted_class']} (Confianza: {confidence:.2%})")
        
        return PredictionResponse(**result)
        
    except ValueError as e:
        # Errores de validación
        raise HTTPException(status_code=400, detail=str(e))
    
    except Exception as e:
        # Errores inesperados
        logger.error(f"💥 Error durante predicción: {e}")
        raise HTTPException(status_code=500, detail="Error interno del servidor")


@app.post("/api/predict-with-heatmap")
async def predict_with_gradcam(file: UploadFile = File(...)):
    """
    🎨 PREDICCIÓN CON MAPA DE CALOR GRAD-CAM
    
    Muestra visualmente qué áreas de la radiografía influyeron en la decisión del modelo.
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    try:
        contents = await file.read()
        ImageProcessor.validate_image(contents)
        
        # Preprocesar
        img_array = ImageProcessor.preprocess_for_model(contents)
        
        # Validar que sea radiografía
        is_valid, msg = ImageProcessor.is_valid_xray(img_array)
        if not is_valid:
            raise HTTPException(status_code=400, detail=msg)
        
        # Predicción
        result = detector.predict(img_array)
        
        # Generar Grad-CAM
        last_conv_layer = detector.get_last_conv_layer_name()
        heatmap = ImageProcessor.create_gradcam_heatmap(
            img_array,
            detector.model,
            last_conv_layer
        )
        
        # Superponer heatmap
        heatmap_overlay = ImageProcessor.overlay_heatmap_on_image(
            contents,
            heatmap,
            alpha=0.4
        )
        
        # Codificar a base64
        heatmap_base64 = base64.b64encode(heatmap_overlay).decode('utf-8')
        
        return {
            **result,
            "heatmap": f"data:image/png;base64,{heatmap_base64}",
            "validation_passed": True,
            "message": "Mapa de calor generado. Las zonas rojas indican áreas de alta activación.",
            "timestamp": datetime.now().isoformat()
        }
        
    except Exception as e:
        logger.error(f"Error en Grad-CAM: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/generate-report")
async def generate_pdf_report(
    file: UploadFile = File(...),
    patient_id: Optional[str] = Query("P-UNKNOWN"),
    age: Optional[int] = Query(None),
    gender: Optional[str] = Query(None),
    include_heatmap: bool = Query(False)
):
    """
    📄 GENERACIÓN DE REPORTE PDF PROFESIONAL
    
    Crea un documento médico completo con:
    - Información del paciente
    - Resultados del diagnóstico
    - Mapa de calor (opcional)
    - Disclaimer legal
    """
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    try:
        contents = await file.read()
        ImageProcessor.validate_image(contents)
        
        # Preprocesar
        img_array = ImageProcessor.preprocess_for_model(contents)
        
        # Validar radiografía
        is_valid, msg = ImageProcessor.is_valid_xray(img_array)
        if not is_valid:
            raise HTTPException(status_code=400, detail=msg)
        
        # Predicción
        result = detector.predict(img_array)
        
        # Info del paciente
        patient_info = {
            "patient_id": patient_id,
            "age": age,
            "gender": gender
        }
        
        # Generar heatmap si se solicita
        heatmap_base64 = None
        if include_heatmap:
            last_conv_layer = detector.get_last_conv_layer_name()
            heatmap = ImageProcessor.create_gradcam_heatmap(
                img_array, detector.model, last_conv_layer
            )
            heatmap_overlay = ImageProcessor.overlay_heatmap_on_image(
                contents, heatmap
            )
            heatmap_base64 = base64.b64encode(heatmap_overlay).decode('utf-8')
        
        # Generar PDF
        pdf_bytes = ReportGenerator.create_diagnosis_report(
            prediction_data=result,
            patient_info=patient_info,
            include_heatmap=include_heatmap,
            heatmap_base64=heatmap_base64
        )
        
        # Retornar PDF
        filename = f"pneumonia_diagnosis_{patient_id}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
        
        return StreamingResponse(
            io.BytesIO(pdf_bytes),
            media_type="application/pdf",
            headers={"Content-Disposition": f"attachment; filename={filename}"}
        )
        
    except Exception as e:
        logger.error(f"Error generando reporte: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model-info")
async def get_model_info():
    """Información técnica del modelo"""
    if not model_loaded:
        raise HTTPException(status_code=503, detail="Modelo no cargado")
    
    return {
        "architecture": "MobileNetV2 (Transfer Learning)",
        "framework": "TensorFlow/Keras",
        "input_shape": f"{settings.IMG_HEIGHT}x{settings.IMG_WIDTH}x3",
        "classes": ["NORMAL", "PNEUMONIA"],
        "preprocessing": [
            "CLAHE contrast enhancement",
            "Resize to 224x224",
            "Normalization [0, 1]"
        ],
        "validation_layers": [
            "Color channel detection",
            "Contrast analysis",
            "Intensity distribution",
            "Edge detection",
            "Bilateral symmetry",
            "Dynamic range check"
        ],
        "features": [
            "Binary classification",
            "Grad-CAM visualization",
            "PDF report generation",
            "Multi-layer fraud detection"
        ],
        "confidence_threshold": settings.CONFIDENCE_THRESHOLD
    }


# ==================== MANEJO DE ERRORES ====================

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": "Endpoint no encontrado"}
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Error interno: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Error interno del servidor"}
    )


# ==================== MAIN ====================

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=settings.DEBUG,
        log_level="info"
    )