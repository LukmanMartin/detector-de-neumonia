# 🏥 Detector de Neumonía con IA

Sistema de diagnóstico asistido por inteligencia artificial que detecta neumonía en radiografías de tórax mediante técnicas de Deep Learning y Computer Vision.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.17-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🎯 ¿Qué hace este proyecto?

Analiza radiografías de tórax y predice si hay signos de neumonía. El sistema incluye:

- **Validación multi-capa** para filtrar imágenes no médicas
- **Visualización Grad-CAM** que muestra qué áreas analizó la IA
- **Generación de informes PDF** con resultados del diagnóstico
- **API REST** documentada con Swagger
- **Interfaz web** moderna y responsive

---

## 🧠 Tecnología

### Backend
- **Framework**: FastAPI
- **ML/CV**: TensorFlow, Keras, OpenCV
- **Modelo**: MobileNetV2 (Transfer Learning)
- **Dataset**: Chest X-Ray Images (Kaggle)

### Frontend
- **Stack**: HTML5, CSS3, JavaScript
- **Diseño**: Glassmorphism, animaciones CSS
- **Sin frameworks** - vanilla JS puro

---

## 🛡️ Sistema de Validación

Antes de analizar cualquier imagen, el sistema verifica 6 características:

1. **Canales de color** - Las radiografías son escala de grises
2. **Contraste** - Alto contraste típico de imágenes médicas
3. **Distribución de intensidades** - Patrón bimodal (aire + huesos)
4. **Estructura anatómica** - Detección de bordes (costillas, diafragma)
5. **Simetría bilateral** - Los pulmones son simétricos
6. **Rango dinámico** - Uso completo del espectro de intensidades

Esto evita que fotos normales (perros, paisajes, selfies) sean clasificadas erróneamente.

---

## 📊 Métricas del Modelo

| Métrica | Valor |
|---------|-------|
| Accuracy | 92.3% |
| Precision | 89.7% |
| Recall | 94.1% |
| F1-Score | 91.8% |

---

## 🚀 Instalación Local

### Requisitos
- Python 3.11+
- pip
- 8GB RAM mínimo

### Backend

```bash
# Clonar repositorio
git clone https://github.com/TU-USUARIO/pneumonia-detector.git
cd pneumonia-detector/backend

# Crear entorno virtual
python -m venv .venv

# Activar entorno
# Windows:
.venv\Scripts\activate
# Mac/Linux:
source .venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt

# Levantar servidor
python app.py
```

El servidor estará en: `http://localhost:8000`

### Frontend

```bash
cd ../frontend

# Opción 1: Abrir directamente
# Doble click en index.html

# Opción 2: Con servidor local
python -m http.server 5500
```

Abre: `http://localhost:5500`

---

## 📁 Estructura del Proyecto

pneumonia-detector/
├── backend/
│   ├── app/
│   │   ├── main.py              # API FastAPI
│   │   ├── config.py            # Configuración
│   │   ├── ml/
│   │   │   └── model.py         # Modelo ML
│   │   └── utils/
│   │       ├── image_processing.py  # Validación + Grad-CAM
│   │       └── pdf_generator.py     # Informes PDF
│   ├── models/
│   │   └── pneumonia_detector.keras
│   ├── app.py                   # Punto de entrada
│   ├── train_model.py           # Script de entrenamiento
│   └── requirements.txt
├── frontend/
│   └── index.html               # Single Page App
└── README.md

---

## 🔌 Uso de la API

### Health Check
```bash
curl http://localhost:8000/health
```

### Predicción Básica
```bash
curl -X POST "http://localhost:8000/api/predict" \
  -F "file=@radiografia.jpg"
```

### Predicción con Heatmap
```bash
curl -X POST "http://localhost:8000/api/predict-with-heatmap" \
  -F "file=@radiografia.jpg"
```

### Generar Informe PDF
```bash
curl -X POST "http://localhost:8000/api/generate-report?patient_id=P001" \
  -F "file=@radiografia.jpg" \
  --output informe.pdf
```

Documentación completa: `http://localhost:8000/docs`

---

## 🎨 Capturas de Pantalla

### Interfaz Principal
*Subir radiografía con drag & drop*

### Análisis en Progreso
*Animación de scanning con validaciones en tiempo real*

### Resultados
*Diagnóstico con barras de probabilidad y descarga de PDF*

---

## 🧪 Entrenar el Modelo (Opcional)

Si quieres entrenar tu propio modelo:

### 1. Descargar Dataset

```bash
# Instalar Kaggle CLI
pip install kaggle

# Descargar dataset (necesitas API token de Kaggle)
kaggle datasets download -d paultimothymooney/chest-xray-pneumonia

# Extraer
unzip chest-xray-pneumonia.zip -d backend/data/
```

### 2. Entrenar

```bash
cd backend
python train_model.py
```

Esto toma 30-60 minutos en un PC estándar.

---

## 🚀 Despliegue en Producción

### Backend (Render)
1. Sube el proyecto a GitHub
2. Crea una cuenta en [Render](https://render.com)
3. Conecta tu repositorio
4. Render detectará `render.yaml` automáticamente
5. Deploy (toma ~5 minutos)

### Frontend (Vercel)
1. Crea una cuenta en [Vercel](https://vercel.com)
2. Importa tu repositorio
3. Root directory: `frontend`
4. Deploy (toma ~2 minutos)

### Actualizar CORS
En `backend/app/main.py`, añade tu dominio de Vercel a `allow_origins`.

---

## ⚠️ Disclaimer Médico

Este sistema es **únicamente con fines educativos**. No reemplaza el diagnóstico de un profesional médico. Cualquier decisión clínica debe ser tomada por personal médico certificado tras revisar las imágenes originales.

---

## 🤝 Contribuciones

Las contribuciones son bienvenidas. Si encuentras un bug o tienes una mejora:

1. Fork el repositorio
2. Crea una rama (`git checkout -b feature/mejora`)
3. Commit tus cambios (`git commit -m 'Añadir mejora'`)
4. Push a la rama (`git push origin feature/mejora`)
5. Abre un Pull Request

---

## 📝 Licencia

MIT License - ver archivo [LICENSE](LICENSE) para más detalles.

---

## 👨‍💻 Autor

**Tu Nombre**
- GitHub: [@tu-usuario](https://github.com/tu-usuario)
- LinkedIn: [Tu Perfil](https://linkedin.com/in/tu-perfil)
- Portfolio: [tu-web.com](https://tu-web.com)

---

## 🙏 Agradecimientos

- Dataset: [Paul Mooney en Kaggle](https://www.kaggle.com/paultimothymooney)


---

**⭐ Si este proyecto te ayudó, dale una estrella en GitHub**