from fpdf import FPDF
from datetime import datetime
from typing import Dict
import base64
import os
import tempfile


class DiagnosisReport(FPDF):
    """Generador de reportes PDF profesionales - Factor WOW para reclutadores[cite: 3]"""
    
    def header(self):
        """Encabezado del PDF[cite: 3]"""
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, 'PNEUMONIA AI DIAGNOSIS REPORT', 0, 1, 'C')
        self.ln(5)
    
    def footer(self):
        """Pie de página del PDF[cite: 3]"""
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')


class ReportGenerator:
    """Genera reportes PDF profesionales del diagnóstico[cite: 3]"""
    
    @staticmethod
    def create_diagnosis_report(
        prediction_data: Dict,
        patient_info: Dict = None,
        include_heatmap: bool = True,
        heatmap_base64: str = None
    ) -> bytes:
        """
        Genera un reporte PDF completo del diagnóstico[cite: 3]
        """
        pdf = DiagnosisReport()
        pdf.add_page()
        
        # --- SECCIÓN: INFORMACIÓN DEL PACIENTE ---[cite: 3]
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, 'PATIENT INFORMATION', 0, 1)
        pdf.set_font('Arial', '', 10)
        
        p_id = patient_info.get('patient_id') if patient_info else 'N/A'
        p_age = patient_info.get('age') if patient_info else 'N/A'
        p_gender = patient_info.get('gender') if patient_info else 'N/A'
        
        pdf.cell(0, 6, f"Patient ID: {p_id}", 0, 1)
        pdf.cell(0, 6, f"Age: {p_age}", 0, 1)
        pdf.cell(0, 6, f"Gender: {p_gender}", 0, 1)
        pdf.cell(0, 6, f"Scan Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", 0, 1)
        pdf.ln(5)
        
        # --- SECCIÓN: RESULTADOS DEL DIAGNÓSTICO ---[cite: 3]
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, 'DIAGNOSIS RESULTS', 0, 1)
        
        predicted_class = prediction_data.get('predicted_class', 'UNKNOWN')
        confidence = prediction_data.get('confidence', 0)
        
        # Color dinámico: Rojo para neumonía, Verde para normal[cite: 3]
        if predicted_class == 'PNEUMONIA':
            pdf.set_text_color(220, 53, 69) 
        else:
            pdf.set_text_color(40, 167, 69)
        
        pdf.set_font('Arial', 'B', 14)
        pdf.cell(0, 10, f"Prediction: {predicted_class}", 0, 1)
        pdf.set_text_color(0, 0, 0) # Reset a negro
        
        pdf.set_font('Arial', '', 10)
        pdf.cell(0, 6, f"Confidence: {confidence:.2%}", 0, 1)
        pdf.ln(3)
        
        # Distribución de probabilidades[cite: 3]
        probs = prediction_data.get('probabilities', {})
        pdf.set_font('Arial', 'B', 11)
        pdf.cell(0, 8, 'Probability Distribution:', 0, 1)
        pdf.set_font('Arial', '', 10)
        pdf.cell(60, 6, f"  NORMAL: {probs.get('NORMAL', 0):.2%}", 0, 1)
        pdf.cell(60, 6, f"  PNEUMONIA: {probs.get('PNEUMONIA', 0):.2%}", 0, 1)
        pdf.ln(5)
        
        # --- SECCIÓN: GRAD-CAM (FACTOR WOW) ---[cite: 3]
        if include_heatmap and heatmap_base64:
            pdf.add_page()
            pdf.set_font('Arial', 'B', 12)
            pdf.cell(0, 10, 'ATTENTION HEATMAP (Grad-CAM)', 0, 1)
            pdf.set_font('Arial', '', 9)
            pdf.multi_cell(0, 5, 
                'The heatmap below shows the regions of the X-ray that the AI model '
                'focused on when making its prediction. Red areas indicate high attention.')
            pdf.ln(3)
            
            try:
                # Decodificar base64 y guardar temporalmente para insertar en PDF[cite: 3]
                if ',' in heatmap_base64:
                    heatmap_base64 = heatmap_base64.split(',')[1]
                
                img_data = base64.b64decode(heatmap_base64)
                
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as tmp:
                    tmp.write(img_data)
                    tmp_path = tmp.name
                
                pdf.image(tmp_path, x=30, w=150)
                os.unlink(tmp_path) # Borrar archivo temporal
                
            except Exception as e:
                pdf.set_font('Arial', 'I', 8)
                pdf.cell(0, 6, f"Note: Heatmap could not be rendered in PDF ({str(e)})", 0, 1)
        
        # --- SECCIÓN: DISCLAIMER MÉDICO ---[cite: 3]
        pdf.add_page()
        pdf.set_font('Arial', 'B', 12)
        pdf.cell(0, 10, 'MEDICAL DISCLAIMER', 0, 1)
        pdf.set_font('Arial', '', 9)
        pdf.multi_cell(0, 5,
            'This AI-based diagnosis is for informational purposes only and should not be '
            'used as a substitute for professional medical advice, diagnosis, or treatment.\n\n'
            'The AI model (MobileNetV2) achieves high accuracy in detecting pneumonia patterns '
            'but final diagnosis must be confirmed by a licensed medical professional.')
        
        pdf.ln(10)
        pdf.set_font('Arial', 'I', 8)
        pdf.cell(0, 5, f'Generated by Pneumonia AI System | Report ID: {datetime.now().strftime("%Y%m%d%H%M%S")}', 0, 1, 'C')
        
        # Retornar como bytes (S = string buffer en latin-1)[cite: 3]
        return pdf.output(dest='S')