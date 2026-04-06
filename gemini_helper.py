import os
import google.generativeai as genai

# Configure Gemini API - Replace with your actual API key
GEMINI_API_KEY = "AIzaSyAfuflbwYAFZei4B8gaCyCKnvNUewyK4Dk"  # Replace this with your key
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

def generate_medical_report(scan_type, label, confidence):
    """
    Generate AI-powered medical report using Google Gemini
    
    Args:
        scan_type: Type of scan (XRAY, MRI, CT)
        label: Prediction label (e.g., "Fracture Detected", "Normal Brain")
        confidence: Confidence percentage
    
    Returns:
        HTML formatted medical report
    """
    try:
        if not GEMINI_API_KEY or GEMINI_API_KEY == "AIzaSyAfuflbwYAFZei4B8gaCyCKnvNUewyK4Dk":
            return f"""
            <div class="medical-report">
                <h3>📋 Medical Analysis Report</h3>
                <p><strong>Scan Type:</strong> {scan_type}</p>
                <p><strong>Diagnosis:</strong> {label}</p>
                <p><strong>Confidence:</strong> {confidence}%</p>
                <hr>
                <p class="error"><em>⚠️ Note: Gemini API key not configured. Please add your API key in gemini_helper.py for detailed AI-generated reports.</em></p>
                <p class="disclaimer"><em>[!] This is an AI-assisted analysis. Please consult with a qualified medical professional for final diagnosis and treatment decisions.</em></p>
            </div>
            """
        
        # Initialize Gemini model
        model = genai.GenerativeModel('gemini-1.5-pro')
        
        # Create prompt for medical report
        prompt = f"""You are a medical AI assistant. Generate a professional medical report for a {scan_type} scan analysis.

**Scan Details:**
- Type: {scan_type}
- Diagnosis: {label}
- Model Confidence: {confidence}%

Please provide a structured medical report with:

1. **Summary of Findings**: Brief overview of what was detected
2. **Clinical Interpretation**: What this means from a medical perspective
3. **Recommendations**: 
   - Immediate actions if abnormality detected
   - Follow-up recommendations
   - When to seek medical attention
4. **Important Notes**: 
   - Limitations of AI analysis
   - Need for professional medical review

Keep the tone professional but understandable for patients. Format with clear sections."""

        # Generate report
        response = model.generate_content(prompt)
        report_text = response.text
        
        # Convert markdown-style formatting to HTML
        report_text = report_text.replace('**', '<strong>').replace('**', '</strong>')
        report_text = report_text.replace('*', '<em>').replace('*', '</em>')
        report_text = report_text.replace('\n\n', '</p><p>')
        report_text = report_text.replace('\n', '<br>')
        
        # Format as HTML
        report_html = f"""
        <div class="medical-report">
            <h3>🤖 AI-Generated Medical Report</h3>
            <div class="report-header">
                <p><strong>Scan Type:</strong> {scan_type}</p>
                <p><strong>Diagnosis:</strong> <span class="diagnosis-label">{label}</span></p>
                <p><strong>Model Confidence:</strong> {confidence}%</p>
            </div>
            <hr>
            <div class="report-content">
                <p>{report_text}</p>
            </div>
            <hr>
            <p class="disclaimer">⚠️ <strong>Important Disclaimer:</strong> This is an AI-assisted analysis and should NOT replace professional medical diagnosis. Always consult with qualified healthcare professionals for final diagnosis and treatment decisions.</p>
        </div>
        """
        
        return report_html
        
    except Exception as e:
        # Fallback report if Gemini API fails
        error_message = str(e)
        
        # Provide helpful error messages
        if "API_KEY" in error_message.upper() or "INVALID" in error_message.upper():
            error_detail = "Invalid or missing API key. Please check your Gemini API key."
        elif "QUOTA" in error_message.upper():
            error_detail = "API quota exceeded. Please check your Gemini API usage limits."
        elif "404" in error_message:
            error_detail = "Model not found. Using 'gemini-pro' model."
        else:
            error_detail = error_message
        
        return f"""
        <div class="medical-report">
            <h3>📋 Medical Analysis Report</h3>
            <div class="report-header">
                <p><strong>Scan Type:</strong> {scan_type}</p>
                <p><strong>Diagnosis:</strong> <span class="diagnosis-label">{label}</span></p>
                <p><strong>Model Confidence:</strong> {confidence}%</p>
            </div>
            <hr>
            <div class="basic-report">
                <h4>Analysis Results:</h4>
                <p>The AI model has analyzed the {scan_type} scan with a confidence level of {confidence}%.</p>
                <p><strong>Result:</strong> {label}</p>
            </div>
            <hr>
            <p class="error">⚠️ <em>Error generating detailed AI report: {error_detail}</em></p>
            <p class="disclaimer">⚠️ <strong>Important:</strong> This is an AI-assisted analysis. Please consult with a qualified medical professional for final diagnosis and treatment decisions.</p>
        </div>
        """
