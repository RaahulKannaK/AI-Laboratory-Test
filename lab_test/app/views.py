from django.shortcuts import render, redirect
from django.contrib import messages
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from .models import LabReport
import os
import re
import json
import logging

# Setup logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Import new modules
try:
    from .ml_model import predict_health_risks, train_models
    from .ai_engine import analyze_page, generate_overall_summary
    ML_AVAILABLE = True
    logger.info("✅ ML modules loaded successfully")
except ImportError as e:
    ML_AVAILABLE = False
    logger.warning(f"⚠️ ML modules not available: {e}")


# ==================== HELPER FUNCTIONS FOR TEMPLATE STYLING ====================
@csrf_exempt
def save_report_api(request):
    """
    Save analyzed report to database and return report_id for redirect to result.html
    """
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        data = json.loads(request.body)
        patient = data.get('patient', {})
        values = data.get('values', {})
        
        # Get actual database columns (not just model fields)
        from django.db import connection
        with connection.cursor() as cursor:
            cursor.execute(f"SHOW COLUMNS FROM {LabReport._meta.db_table}")
            db_columns = [row[0] for row in cursor.fetchall()]
        
        # Build create kwargs with only existing DB columns
        create_kwargs = {
            'name': patient.get('name', 'Unknown'),
            'age': int(patient.get('age', 0)) if patient.get('age') else 0,
            'gender': patient.get('gender', 'Unknown'),
        }
        
        # Only add fields that exist in database
        lab_fields = ['hemoglobin', 'glucose', 'hba1c', 'cholesterol', 
                     'hdl', 'ldl', 'triglycerides', 'wbc', 'platelets']
        
        for field in lab_fields:
            if field in db_columns and values.get(field) is not None:
                create_kwargs[field] = values[field]
        
        # Create report
        report = LabReport.objects.create(**create_kwargs)
        
        # Calculate risks...
        try:
            from .ai_engine import analyze_hemoglobin, analyze_glucose, analyze_cholesterol, explain_wbc
            
            risk_levels = []
            
            if report.hemoglobin:
                result = analyze_hemoglobin(report.hemoglobin, report.gender, report.age)
                report.risk_anemia = result.get('risk_level')
                risk_levels.append(result.get('risk_level'))
                
            if report.glucose:
                result = analyze_glucose(report.glucose)
                report.risk_diabetes = result.get('risk_level')
                risk_levels.append(result.get('risk_level'))
                
            if report.cholesterol:
                result = analyze_cholesterol(report.cholesterol, report.hdl, report.ldl, report.triglycerides)
                report.risk_cardiac = result.get('risk_level')
                risk_levels.append(result.get('risk_level'))
                
            if report.wbc:
                result = explain_wbc(report.wbc)
                risk_levels.append('Low' if result['status'] == 'normal' else 'Medium')
            
            # Calculate overall risk
            if 'High' in risk_levels:
                report.overall_risk = 'High'
            elif 'Medium' in risk_levels:
                report.overall_risk = 'Medium'
            else:
                report.overall_risk = 'Low'
                
            report.save()
                
        except ImportError as e:
            logger.warning(f"AI engine not available: {e}")
            
        return JsonResponse({
            'success': True,
            'report_id': report.id,
            'message': 'Report saved successfully'
        })
        
    except Exception as e:
        logger.exception("Error saving report")
        return JsonResponse({
            'success': False,
            'error': str(e)
        }, status=500)

def get_status_class(status):
    """Convert status to CSS class for styling"""
    if not status:
        return 'normal'
    status = str(status).lower()
    if status in ['normal', 'low', 'good', 'optimal', 'desirable']:
        return 'normal'
    elif status in ['borderline', 'medium', 'warning', 'pre-diabetes', 'near optimal', 'mild']:
        return 'warning'
    else:
        return 'danger'

def get_risk_class(risk):
    """Convert risk level to CSS class"""
    if not risk:
        return 'low'
    risk = str(risk).lower()
    if risk == 'low':
        return 'low'
    elif risk == 'medium':
        return 'medium'
    else:
        return 'high'

def get_overall_status(risk_levels):
    """Determine overall status banner"""
    if 'High' in risk_levels:
        return 'danger'
    elif 'Medium' in risk_levels:
        return 'warning'
    else:
        return 'normal'

def get_recommendation(analyses, overall_risk):
    """Generate simple recommendation"""
    if overall_risk == 'High':
        return "⚠️ Please consult a doctor soon. Some values need medical attention. Don't ignore these results."
    elif overall_risk == 'Medium':
        return "ℹ️ Some values are borderline. Improve your diet, exercise daily, and retest in 3 months."
    else:
        return "✅ Great job! Maintain your healthy lifestyle with balanced diet and regular exercise."


# ==================== MAIN VIEWS ====================

def home(request):
    """Main view"""
    logger.debug("Home page accessed")
    return render(request, "index.html")


def history(request):
    """List all reports"""
    reports = LabReport.objects.all().order_by('-date')
    return render(request, "history.html", {'reports': reports})


def clear(request):
    """Clear session"""
    request.session.flush()
    return redirect('home')


def report_detail(request, report_id):
    """View specific report with modern styling - shows comprehensive page analysis"""
    try:
        from .ai_engine import (
            analyze_hemoglobin_enhanced as analyze_hemoglobin,
            analyze_glucose,
            analyze_cholesterol,
            explain_wbc,
            analyze_lymphocyte,
            analyze_eosinophils
        )
        
        report = LabReport.objects.get(id=report_id)
        
        # Build page_analyses structure like api/analyze endpoint
        page_analyses = []
        detailed_analysis = []
        findings = []
        risk_levels = []
        
        # Analyze each test and build comprehensive structure
        if report.hemoglobin:
            result = analyze_hemoglobin(report.hemoglobin, report.gender, report.age)
            detailed_analysis.append(result)
            findings.append({
                "test": "Hemoglobin",
                "status": result["status"],
                "message": result["message"]
            })
            risk_levels.append(result.get('risk_level', 'Low'))
        
        if report.glucose:
            result = analyze_glucose(report.glucose)
            detailed_analysis.append(result)
            findings.append({
                "test": "Blood Sugar",
                "status": result["status"],
                "message": result["message"]
            })
            risk_levels.append(result.get('risk_level', 'Low'))
        
        if report.cholesterol:
            result = analyze_cholesterol(
                report.cholesterol,
                report.ldl,
                report.hdl,
                report.triglycerides
            )
            detailed_analysis.append(result)
            findings.append({
                "test": "Cholesterol",
                "status": result["status"],
                "message": result["message"]
            })
            risk_levels.append(result.get('risk_level', 'Low'))
        
        if report.wbc:
            result = explain_wbc(report.wbc)
            detailed_analysis.append(result)
            findings.append({
                "test": "White Blood Cells",
                "status": result["status"],
                "message": result["message"]
            })
            risk_levels.append('Low' if result['status'] == 'normal' else 'Medium')
        
        # NEW TESTS - Lymphocyte and Eosinophils
        if report.lymphocyte:
            result = analyze_lymphocyte(report.lymphocyte)
            detailed_analysis.append(result)
            findings.append({
                "test": "Lymphocyte",
                "status": result["status"],
                "message": result["interpretation"]["patient_friendly"]
            })
            if result["status"] != "normal":
                risk_levels.append("Medium")
        
        if report.eosinophils:
            result = analyze_eosinophils(report.eosinophils)
            detailed_analysis.append(result)
            findings.append({
                "test": "Eosinophils",
                "status": result["status"],
                "message": result["interpretation"]["patient_friendly"]
            })
            if result["status"] != "normal":
                risk_levels.append("Low" if result["severity"] == "mild" else "Medium")
        
        # Determine overall risk
        if 'High' in risk_levels:
            overall_risk = 'High'
            overall_status = 'danger'
        elif 'Medium' in risk_levels:
            overall_risk = 'Medium'
            overall_status = 'attention'
        else:
            overall_risk = 'Low'
            overall_status = 'normal'
        
        # Build page analysis structure (like api/analyze)
        page_analysis = {
            "page_number": 1,
            "heading": "Lab Report Analysis",
            "summary": generate_page_summary(findings, overall_status),
            "detailed_analysis": detailed_analysis,
            "findings": findings,
            "clinical_context": generate_clinical_context_for_report(findings),
            "risk_assessment": {
                "level": overall_status,
                "confidence": "high",
                "factors": [f"{len([f for f in findings if f['status'] != 'normal'])} values need attention"] if any(f['status'] != 'normal' for f in findings) else ["All values normal"]
            },
            "recommendations": generate_recommendations_list(overall_status, findings),
            "tests_found": [d["test_name"] for d in detailed_analysis]
        }
        
        page_analyses = [page_analysis]
        
        # Overall summary
        overall_summary = generate_overall_summary_text(report, page_analyses)
        
        # Recommendation
        recommendation = get_recommendation_text(overall_status)
        
        # Legacy context for backward compatibility
        context = {
            'report': report,
            'patient': {
                'name': report.name,
                'age': report.age,
                'gender': report.gender
            },
            'overall_status': overall_status,
            'overall_summary': overall_summary,
            'page_analyses': page_analyses,  # NEW - comprehensive analysis
            'recommendations': page_analysis["recommendations"],
            
            # Legacy individual test data (for old template compatibility)
            'hb': format_legacy_data(detailed_analysis, 'Hemoglobin', 'g/dL', '13.8-17.2 (M), 12.1-15.1 (F)'),
            'glucose': format_legacy_data(detailed_analysis, 'Blood Sugar (Glucose)', 'mg/dL', '70-100'),
            'chol': format_legacy_cholesterol(detailed_analysis, report),
            'wbc': format_legacy_data(detailed_analysis, 'White Blood Cells', 'K/μL', '4.5-11.0'),
            
            'summary': {
                'total_tests': len(detailed_analysis),
                'abnormal_count': len([f for f in findings if f['status'] != 'normal']),
                'categories_at_risk': len([r for r in risk_levels if r == 'High'])
            },
            'recommendation': recommendation
        }
        
        return render(request, "result.html", context)
        
    except LabReport.DoesNotExist:
        messages.error(request, "Report not found")
        return redirect('history')


# Helper functions for report_detail

def generate_page_summary(findings, overall_status):
    """Generate summary like api/analyze"""
    total = len(findings)
    abnormal = [f for f in findings if f['status'] != 'normal']
    normal = [f for f in findings if f['status'] == 'normal']
    
    if overall_status == 'normal':
        return f"✅ ASSESSMENT: Healthy Profile\n\nFound {total} tests. All values are within healthy ranges. This is a positive indicator that your immune system and blood chemistry are functioning as expected."
    else:
        return f"⚠️ ASSESSMENT: Attention Needed\n\nFound {total} tests. {len(abnormal)} value(s) need attention. While this warrants monitoring, isolated abnormalities often resolve with lifestyle adjustments."


def generate_clinical_context_for_report(findings):
    """Generate clinical context"""
    abnormal = [f for f in findings if f['status'] != 'normal']
    
    if not abnormal:
        return "Your blood work shows a healthy immune profile. All values fall within ranges associated with reduced risk of infection, anemia, and metabolic disorders."
    
    contexts = []
    for finding in abnormal:
        if 'lymphocyte' in finding['test'].lower():
            contexts.append("Elevated lymphocytes usually indicate your body recently fought a viral infection or is responding to stress. This is typically temporary.")
        elif 'eosinophil' in finding['test'].lower():
            contexts.append("Elevated eosinophils suggest possible allergic response or exposure to irritants. Consider recent environmental changes or seasonal factors.")
    
    return " ".join(contexts) if contexts else "Some values are outside typical ranges, but this often resolves spontaneously."


def generate_recommendations_list(overall_status, findings):
    """Generate recommendations like api/analyze"""
    recommendations = []
    
    if overall_status == 'normal':
        recommendations.append({
            "priority": "maintenance",
            "action": "Continue current healthy lifestyle",
            "rationale": "Your markers indicate good immune function",
            "timeline": "Next check in 6-12 months"
        })
    elif overall_status == 'attention':
        recommendations.append({
            "priority": "monitoring",
            "action": "Lifestyle optimization and retest",
            "rationale": "Single abnormalities often resolve with basic improvements",
            "timeline": "Retest in 4-6 weeks"
        })
    else:
        recommendations.append({
            "priority": "medical_follow_up",
            "action": "Schedule consultation with healthcare provider",
            "rationale": "Multiple abnormalities require professional correlation",
            "timeline": "Within 1-2 weeks"
        })
    
    # Add specific recommendations based on findings
    for finding in findings:
        if finding['status'] != 'normal':
            if 'glucose' in finding['test'].lower():
                recommendations.append("Reduce sugar intake and increase physical activity to 30 minutes daily")
            elif 'cholesterol' in finding['test'].lower():
                recommendations.append("Reduce saturated fats, increase fiber intake, and consider omega-3 supplements")
            elif 'hemoglobin' in finding['test'].lower():
                recommendations.append("Increase iron-rich foods (spinach, lentils, red meat) and vitamin C intake")
    
    return recommendations


def generate_overall_summary_text(report, page_analyses):
    """Generate comprehensive overall summary"""
    page = page_analyses[0]
    tests_found = page.get('tests_found', [])
    findings = page.get('findings', [])
    
    summary = f"""🏥 COMPREHENSIVE HEALTH ANALYSIS REPORT

📋 Report Overview:
• Patient: {report.name}, {report.age} years ({report.gender})
• Tests Reviewed: {len(tests_found)}
• Analysis Date: {report.date.strftime('%B %d, %Y') if report.date else 'Today'}

🔬 Tests Analyzed: {', '.join(tests_found)}

💡 Key Findings:
"""
    
    normal_count = len([f for f in findings if f['status'] == 'normal'])
    abnormal_count = len([f for f in findings if f['status'] != 'normal'])
    
    if normal_count > 0:
        summary += f"\n✅ Healthy Results ({normal_count}): "
        summary += ', '.join([f['test'] for f in findings if f['status'] == 'normal'])
    
    if abnormal_count > 0:
        summary += f"\n\n⚠️ Values Requiring Attention ({abnormal_count}):"
        for f in findings:
            if f['status'] != 'normal':
                summary += f"\n   • {f['test']}: {f['message']}"
    
    summary += f"""

🎯 Clinical Interpretation:
{page.get('clinical_context', 'Analysis complete.')}

📋 Recommended Actions:
"""
    
    for rec in page.get('recommendations', []):
        if isinstance(rec, dict):
            summary += f"\n• {rec['action']} - {rec['rationale']} ({rec['timeline']})"
        else:
            summary += f"\n• {rec}"
    
    summary += """

⚕️ Important Disclaimer:
This analysis is generated by AI to help you understand your lab results. It does not replace professional medical advice, diagnosis, or treatment. Always consult with a qualified healthcare provider for interpretation specific to your health history and symptoms."""
    
    return summary


def get_recommendation_text(overall_status):
    """Get simple recommendation text"""
    if overall_status == 'normal':
        return "✅ Great job! Maintain your healthy lifestyle with balanced diet and regular exercise."
    elif overall_status == 'attention':
        return "ℹ️ Some values need attention. Improve your diet, exercise daily, and retest in 3 months."
    else:
        return "⚠️ Please consult a doctor soon. Some values need medical attention. Don't ignore these results."


def format_legacy_data(detailed_analysis, test_name, unit, ref_range):
    """Format data for legacy template compatibility"""
    for data in detailed_analysis:
        if data.get('test_name') == test_name:
            return {
                'value': data.get('value'),
                'unit': unit,
                'status': data.get('status', 'Normal').capitalize(),
                'status_class': get_status_class(data.get('status')),
                'message': data.get('message', ''),
                'risk': data.get('risk_level', 'Low'),
                'risk_class': get_risk_class(data.get('risk_level')),
                'reference_range': ref_range
            }
    return None


def format_legacy_cholesterol(detailed_analysis, report):
    """Format cholesterol for legacy template"""
    for data in detailed_analysis:
        if data.get('test_name') == 'Cholesterol':
            return {
                'value': data.get('value'),
                'unit': 'mg/dL',
                'status': data.get('status', 'Normal').capitalize(),
                'status_class': get_status_class(data.get('status')),
                'message': data.get('message', ''),
                'risk': data.get('risk_level', 'Low'),
                'risk_class': get_risk_class(data.get('risk_level')),
                'reference_range': '<200',
                'ldl': report.ldl,
                'hdl': report.hdl
            }
    return None
# ==================== API ENDPOINTS ====================

@csrf_exempt
def upload_and_extract(request):
    """
    Step 1: Extract patient info + auto-detect headings from uploaded file
    """
    logger.debug("=" * 50)
    logger.debug("UPLOAD API CALLED")
    logger.debug(f"Method: {request.method}")
    logger.debug(f"FILES: {request.FILES}")
    
    if request.method != "POST":
        logger.error("Not a POST request")
        return JsonResponse({'error': 'POST required'}, status=405)
    
    try:
        uploaded_file = request.FILES.get('lab_report')
        logger.debug(f"Uploaded file: {uploaded_file}")
        
        if not uploaded_file:
            logger.error("No file in request")
            return JsonResponse({'error': 'No file uploaded'}, status=400)
        
        logger.debug(f"File name: {uploaded_file.name}")
        logger.debug(f"File size: {uploaded_file.size}")
        logger.debug(f"Content type: {uploaded_file.content_type}")
        
        # Validate
        ext = os.path.splitext(uploaded_file.name)[1].lower()
        logger.debug(f"File extension: {ext}")
        
        # Save file
        from django.core.files.storage import FileSystemStorage
        fs = FileSystemStorage(location='media/lab_reports/')
        filename = fs.save(uploaded_file.name, uploaded_file)
        file_path = fs.path(filename)
        logger.debug(f"File saved to: {file_path}")
        
        # Extract with high accuracy
        logger.debug("Starting extraction...")
        extracted_data = extract_report_high_accuracy(file_path)
        logger.debug(f"Extraction result: {extracted_data}")
        
        if not extracted_data:
            logger.error("Extraction returned None")
            return JsonResponse({
                'success': False,
                'error': 'Could not extract data from file'
            })
        
        logger.debug(f"Pages found: {extracted_data['page_count']}")
        logger.debug(f"Headings detected: {extracted_data['headings']}")
        logger.debug(f"Patient info: {extracted_data['patient']}")
        logger.debug(f"Values found: {extracted_data['all_values']}")
        
        return JsonResponse({
            'success': True,
            'filename': filename,
            'patient': extracted_data['patient'],
            'structure': {
                'pages': extracted_data['page_count'],
                'headings': extracted_data['headings'],
                'page_details': extracted_data['page_details']
            },
            'lab_values': extracted_data['all_values'],
            'message': f"Analyzed {extracted_data['page_count']} page(s). Found {len(extracted_data['all_values'])} test values."
        })
        
    except Exception as e:
        logger.exception("Error in upload_and_extract")
        return JsonResponse({'success': False, 'error': str(e)})


@csrf_exempt
def api_analyze(request):
    """
    Step 2: ML analysis + simple explanations
    """
    logger.debug("=" * 50)
    logger.debug("ANALYZE API CALLED")
    
    if request.method != "POST":
        return JsonResponse({"error": "POST required"}, status=405)
    
    try:
        data = json.loads(request.body)
        logger.debug(f"Received data: {data}")
        
        patient = data.get("patient", {})
        values = data.get("values", {})
        page_details = data.get("page_details", [])
        
        age = int(patient.get("age", 0)) if patient.get("age") else 30
        gender = patient.get("gender", "M")
        
        logger.debug(f"Patient: age={age}, gender={gender}")
        logger.debug(f"Values: {values}")
        
        # Analyze each page
        page_analyses = []
        for i, page in enumerate(page_details, 1):
            page_values = page.get("values", {})
            logger.debug(f"Analyzing page {i}: {page_values}")
            if page_values:
                analysis = analyze_page(page_values, i)
                page_analyses.append(analysis)
                logger.debug(f"Page {i} analysis: {analysis}")
        
        # ML Prediction
        ml_results = None
        if ML_AVAILABLE:
            logger.debug("Running ML prediction...")
            ml_results = predict_health_risks(
                age=age, gender=gender,
                hemoglobin=values.get("hemoglobin"),
                wbc=values.get("wbc"), platelets=values.get("platelets"),
                glucose=values.get("glucose"),
                cholesterol=values.get("cholesterol"),
                ldl=values.get("ldl"), hdl=values.get("hdl"),
                triglycerides=values.get("triglycerides")
            )
            logger.debug(f"ML results: {ml_results}")
        
        # Generate summary
        overall_summary = generate_overall_summary(page_analyses, ml_results) if ML_AVAILABLE else "Analysis complete."
        
        return JsonResponse({
            "success": True,
            "patient": patient,
            "page_analyses": page_analyses,
            "ml_predictions": ml_results,
            "overall_summary": overall_summary,
            "recommendation": ml_results.get("summary", {}).get("recommendation", "Consult a doctor") if ml_results else "Please consult a doctor."
        })
        
    except Exception as e:
        logger.exception("Error in api_analyze")
        return JsonResponse({"success": False, "error": str(e)})


def train_models_view(request):
    """Retrain ML models"""
    if not ML_AVAILABLE:
        return JsonResponse({"success": False, "error": "ML not available"})
    
    try:
        train_models()
        return JsonResponse({"success": True, "message": "Models trained!"})
    except Exception as e:
        return JsonResponse({"success": False, "error": str(e)})


# ==================== EXTRACTION FUNCTIONS ====================

def extract_report_high_accuracy(file_path):
    """
    Extract data with auto-heading detection from file
    """
    logger.debug(f"Extracting from: {file_path}")
    
    results = {
        "patient": {},
        "page_count": 0,
        "headings": [],
        "page_details": [],
        "all_values": {}
    }
    
    file_ext = os.path.splitext(file_path)[1].lower()
    logger.debug(f"File type: {file_ext}")
    
    try:
        if file_ext == '.pdf':
            # PDF extraction
            try:
                import pdfplumber
                logger.debug("Using pdfplumber for PDF")
            except ImportError:
                logger.error("pdfplumber not installed")
                return None
            
            with pdfplumber.open(file_path) as pdf:
                results["page_count"] = len(pdf.pages)
                logger.debug(f"PDF has {len(pdf.pages)} pages")
                
                for i, page in enumerate(pdf.pages, 1):
                    logger.debug(f"Processing page {i}...")
                    text = page.extract_text() or ""
                    logger.debug(f"Page {i} text length: {len(text)}")
                    
                    # Extract from this page
                    page_data = extract_from_page_text(text, i)
                    results["page_details"].append(page_data)
                    
                    # Auto-detect heading from this page
                    detected_heading = auto_detect_heading(text)
                    page_data["heading"] = detected_heading
                    logger.debug(f"Page {i} heading: {detected_heading}")
                    
                    if detected_heading:
                        results["headings"].append(detected_heading)
                    
                    # Merge values
                    for key, value in page_data.get("values", {}).items():
                        if value and key not in results["all_values"]:
                            results["all_values"][key] = value
            
            # Patient info from first page
            if results["page_details"]:
                first_page_text = results["page_details"][0].get("raw_text", "")
                results["patient"] = extract_patient_info_advanced(first_page_text)
                logger.debug(f"Patient extracted: {results['patient']}")
        
        else:
            # Image extraction
            logger.debug("Processing as image...")
            results["page_count"] = 1
            page_data = extract_with_ocr(file_path)
            results["page_details"].append(page_data)
            results["headings"] = [page_data.get("heading", "Unknown")]
            results["patient"] = page_data.get("patient", {})
            results["all_values"] = page_data.get("values", {})
        
        logger.debug(f"Extraction complete. Found {len(results['all_values'])} values")
        return results
        
    except Exception as e:
        logger.exception("Extraction failed")
        return None


def auto_detect_heading(text):
    """
    AUTO-DETECT heading from actual text content
    No manual headings - all from file
    """
    if not text:
        return "Unknown"
    
    text_upper = text.upper()
    
    # Priority order - most specific first
    heading_patterns = [
        # CBC / Blood
        (r'COMPLETE\s+BLOOD\s+COUNT|CBC|HEMOGLOBIN|HB\s+TEST|BLOOD\s+CELL\s+COUNT', "CBC (Blood Count)"),
        (r'RBC|RED\s+BLOOD\s+CELL|WBC|WHITE\s+BLOOD\s+CELL|PLATELET\s+COUNT', "Blood Cell Analysis"),
        
        # Diabetes / Glucose
        (r'HBA1C|GLYCOSYLATED\s+HEMOGLOBIN|A1C\s+TEST', "HbA1c (3-Month Sugar)"),
        (r'FASTING\s+BLOOD\s+SUGAR|FBS|GLUCOSE\s+TEST|BLOOD\s+SUGAR', "Blood Sugar Test"),
        (r'DIABETES\s+SCREENING|DIABETIC\s+PROFILE', "Diabetes Screening"),
        
        # Lipid / Heart
        (r'LIPID\s+PROFILE|CHOLESTEROL\s+PANEL|LIPID\s+PANEL', "Lipid Profile (Heart)"),
        (r'TRIGLYCERIDES|HDL|LDL|TOTAL\s+CHOLESTEROL', "Cholesterol Tests"),
        
        # Liver
        (r'LIVER\s+FUNCTION|LFT|HEPATIC\s+FUNCTION|SGPT|SGOT|BILIRUBIN', "Liver Function"),
        
        # Kidney
        (r'KIDNEY\s+FUNCTION|RENAL\s+FUNCTION|KFT|CREATININE|BUN|UREA', "Kidney Function"),
        
        # Thyroid
        (r'THYROID\s+PROFILE|TSH|T3|T4|THYROID\s+FUNCTION', "Thyroid Test"),
        
        # Urine
        (r'URINE\s+ANALYSIS|URINE\s+TEST|URINALYSIS', "Urine Test"),
        
        # General
        (r'BLOOD\s+TEST|LAB\s+REPORT|MEDICAL\s+REPORT', "General Blood Tests"),
    ]
    
    for pattern, heading_name in heading_patterns:
        if re.search(pattern, text_upper):
            logger.debug(f"Matched pattern: {pattern} -> {heading_name}")
            return heading_name
    
    # If no specific pattern matched, try to infer from content
    if 'HEMOGLOBIN' in text_upper or 'HB' in text_upper:
        return "Blood Tests"
    if 'GLUCOSE' in text_upper or 'SUGAR' in text_upper:
        return "Blood Sugar Tests"
    if 'CHOLESTEROL' in text_upper:
        return "Heart Health Tests"
    
    return "General Tests"


def extract_from_page_text(text, page_num):
    """Extract data from single page"""
    return {
        "page_number": page_num,
        "heading": None,  # Will be filled by auto_detect_heading
        "values": extract_lab_values_advanced(text),
        "raw_text": text,  # Keep for heading detection
        "text_sample": text[:300] if text else ""
    }


def extract_lab_values_advanced(text):
    values = {}
    if not text:
        return values

    lines = text.split('\n')

    for line in lines:
        clean_line = line.strip()

        # ✅ Hemoglobin (handles broken OCR too)
        if re.search(r'hemoglobin|hb', clean_line, re.IGNORECASE):
            match = re.search(r'(\d+\.?\d*)', clean_line)
            if match:
                val = float(match.group(1))
                if 5 <= val <= 20:
                    values['hemoglobin'] = val

        # ✅ WBC
        if re.search(r'wbc|white blood', clean_line, re.IGNORECASE):
            match = re.search(r'(\d+\.?\d*)', clean_line)
            if match:
                val = float(match.group(1))
                if 2 <= val <= 50:
                    values['wbc'] = val

        # ✅ Lymphocyte (example from your OCR)
        if re.search(r'lymphocyte', clean_line, re.IGNORECASE):
            match = re.search(r'(\d+\.?\d*)', clean_line)
            if match:
                values['lymphocyte'] = float(match.group(1))

        # ✅ Eosinophils
        if re.search(r'eosinophils', clean_line, re.IGNORECASE):
            match = re.search(r'(\d+\.?\d*)', clean_line)
            if match:
                values['eosinophils'] = float(match.group(1))

    return values

def validate_value_range(test_name, value):
    """Validate medical ranges"""
    ranges = {
        "hemoglobin": (5, 20), "glucose": (50, 500), "hba1c": (3, 20),
        "cholesterol": (100, 400), "ldl": (30, 300), "hdl": (10, 120),
        "triglycerides": (50, 1000), "wbc": (2, 50), "platelets": (50, 800)
    }
    if test_name in ranges:
        low, high = ranges[test_name]
        return low <= value <= high
    return True


def extract_patient_info_advanced(text):
    """Extract patient info"""
    info = {}
    if not text:
        return info
    
    # Name
    name_patterns = [
        r'(?:Patient\s+)?Name[:\s]+([A-Za-z\s\.]{3,40})(?=\s+(?:Age|Sex|Gender|DOB|Date|$))',
        r'Patient[:\s]+([A-Za-z\s\.]{3,40})(?=\s+(?:Age|Sex|Gender|$))',
        r'Name\s*[:\-]\s*([A-Za-z\s\.]+?)(?=\s{2,}|\n|$)',
    ]
    
    for pattern in name_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            name = match.group(1).strip()

            # ✅ Remove full titles properly (before dot removal)
            name = re.sub(r'\b(Mr|Mrs|Ms|Dr)\.?', '', name, flags=re.IGNORECASE)

            # ✅ Remove unwanted trailing words
            name = re.sub(r'\b(Received|Date|Age|Sex|Gender)\b.*', '', name, flags=re.IGNORECASE)

            # ✅ Remove leftover single letters like "s"
            name = re.sub(r'^\s*[a-zA-Z]\s+', '', name)

            # ✅ Clean formatting
            name = name.replace('.', ' ').strip()
            name = re.sub(r'\s+', ' ', name)

            # ✅ Optional: uppercase
            name = name.upper()
            bad_words = ['lab', 'test', 'report', 'hospital', 'clinic', 'center']
            if not any(w in name.lower() for w in bad_words) and len(name) > 2:
                info["name"] = {"value": name, "confidence": 90}
                break
    
    if "name" not in info:
        info["name"] = {"value": None, "confidence": 0}
    
    # Age
    age_patterns = [
        r'Age[:\s/]+(\d{1,3})\s*(?:Y|Years|yrs)?',
        r'(\d{1,3})\s*(?:Y|Years|yrs)[/\s]+(?:Sex|Gender)',
        r'(?:Sex|Gender)[/\s]+(?:M|F|Male|Female)[/\s]+(\d{1,3})',
    ]
    
    for pattern in age_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            try:
                age = int(match.group(1))
                if 0 < age < 120:
                    info["age"] = {"value": age, "confidence": 90}
                    break
            except:
                continue
    
    if "age" not in info:
        info["age"] = {"value": None, "confidence": 0}
    
    # Gender
# ================= AGE + GENDER (FIXED) =================

# ✅ 1. Try combined pattern first (MOST ACCURATE)
    combined_pattern = r'Age\s*&\s*Sex\s*(\d{1,3})\s*/\s*(Male|Female|M|F)'

    match = re.search(combined_pattern, text, re.IGNORECASE)
    if match:
        try:
            age_val = int(match.group(1))
            g = match.group(2).upper()

            if 10 <= age_val <= 100:
                info["age"] = {"value": age_val, "confidence": 95}

            gender = "Male" if g in ['M', 'MALE'] else "Female"
            info["gender"] = {"value": gender, "confidence": 95}

        except:
            pass

    # ✅ 2. Fallback AGE
    if "age" not in info:
        age_patterns = [
            r'Age[:\s]+(\d{1,3})',
            r'(\d{1,3})\s*(?:Years|Yrs|Y)',
        ]

        for pattern in age_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                try:
                    age = int(match.group(1))

                    # 🚫 Ignore OCR noise like 1, 2, 3
                    if 10 <= age <= 100:
                        info["age"] = {"value": age, "confidence": 80}
                        break
                except:
                    continue

    if "age" not in info:
        info["age"] = {"value": None, "confidence": 0}

    # ✅ 3. Fallback GENDER
    if "gender" not in info:
        gender_patterns = [
            r'(?:Sex|Gender)[:\s]+(Male|Female)',
            r'\b(Male|Female)\b',
        ]

        for pattern in gender_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                g = match.group(1).upper()
                gender = "Male" if g == "MALE" else "Female"
                info["gender"] = {"value": gender, "confidence": 80}
                break

    if "gender" not in info:
        info["gender"] = {"value": None, "confidence": 0}
    
    # Date
    date_patterns = [
        r'(?:Report\s+)?Date[:\s]+(\d{1,2}[-/\.]\d{1,2}[-/\.]\d{2,4})',
        r'(\d{1,2}[-/\.]\w{3,}[-/\.]\d{4})',
        r'Date\s*:\s*(\d{1,2}\s+\w+\s+\d{4})',
    ]
    
    for pattern in date_patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            info["report_date"] = {"value": match.group(1), "confidence": 85}
            break
    
    if "report_date" not in info:
        info["report_date"] = {"value": None, "confidence": 0}
    
    return info


def extract_with_ocr(image_path):
    """OCR for images"""
    logger.debug(f"OCR for: {image_path}")
    
    try:
        import pytesseract
        from PIL import Image, ImageEnhance, ImageFilter
        
        img = Image.open(image_path)
        img = img.convert('L')
        enhancer = ImageEnhance.Contrast(img)
        img = enhancer.enhance(2.0)
        img = img.filter(ImageFilter.SHARPEN)
        
        text = pytesseract.image_to_string(img)
        logger.debug(f"OCR text length: {len(text)}")
        
        # Auto-detect heading from OCR text
        detected_heading = auto_detect_heading(text)
        
        return {
            "page_number": 1,
            "heading": detected_heading,
            "patient": extract_patient_info_advanced(text),
            "values": extract_lab_values_advanced(text),
            "raw_text": text,
            "text_sample": text[:300]
        }
    except Exception as e:
        logger.exception("OCR failed")
        return {
            "page_number": 1,
            "heading": "Unknown",
            "patient": {},
            "values": {},
            "raw_text": "",
            "text_sample": ""
        }


# ==================== LEGACY PROCESSING ====================

def process_ocr_data(request):
    """Process OCR form submission"""
    logger.debug("Processing OCR form data")
    
    name = request.POST.get('name', '').strip()
    age = request.POST.get('age')
    gender = request.POST.get('gender')
    
    hemoglobin = get_float_or_none(request.POST.get('hemoglobin'))
    glucose = get_float_or_none(request.POST.get('glucose'))
    hba1c = get_float_or_none(request.POST.get('hba1c'))
    cholesterol = get_float_or_none(request.POST.get('cholesterol'))
    hdl = get_float_or_none(request.POST.get('hdl'))
    ldl = get_float_or_none(request.POST.get('ldl'))
    triglycerides = get_float_or_none(request.POST.get('triglycerides'))
    wbc = get_float_or_none(request.POST.get('wbc'))
    platelets = get_float_or_none(request.POST.get('platelets'))
    
    return analyze_and_save(request, name, age, gender,
                          hemoglobin, glucose, hba1c, cholesterol,
                          hdl, ldl, triglycerides, wbc, platelets)


def process_manual_entry(request):
    """Process manual form entry"""
    logger.debug("Processing manual entry")
    
    name = request.POST.get('name', '').strip()
    age = request.POST.get('age')
    gender = request.POST.get('gender')
    
    hemoglobin = get_float_or_none(request.POST.get('hemoglobin'))
    glucose = get_float_or_none(request.POST.get('glucose'))
    hba1c = get_float_or_none(request.POST.get('hba1c'))
    cholesterol = get_float_or_none(request.POST.get('cholesterol'))
    hdl = get_float_or_none(request.POST.get('hdl'))
    ldl = get_float_or_none(request.POST.get('ldl'))
    triglycerides = get_float_or_none(request.POST.get('triglycerides'))
    wbc = get_float_or_none(request.POST.get('wbc'))
    platelets = get_float_or_none(request.POST.get('platelets'))
    
    return analyze_and_save(request, name, age, gender,
                          hemoglobin, glucose, hba1c, cholesterol,
                          hdl, ldl, triglycerides, wbc, platelets)


def get_float_or_none(value):
    """Safely convert to float"""
    if value and str(value).strip():
        try:
            return float(value)
        except ValueError:
            return None
    return None


def analyze_and_save(request, name, age, gender, hemoglobin, glucose, hba1c,
                    cholesterol, hdl=None, ldl=None, triglycerides=None, 
                    wbc=None, platelets=None):
    """Analyze and save with modern context"""
    logger.debug(f"Analyzing for: {name}, age: {age}, gender: {gender}")
    
    # Validation
    if not all([name, age, gender]):
        messages.error(request, "Name, Age and Gender are required")
        return redirect('home')
    
    try:
        age = int(age)
    except ValueError:
        messages.error(request, "Invalid age")
        return redirect('home')
    
    # Need at least 2 values
    core_values = [hemoglobin, glucose, cholesterol]
    if sum(v is not None for v in core_values) < 2:
        messages.error(request, "Please provide at least 2 lab values")
        return redirect('home')
    
    # Import ai_engine
    from .ai_engine import analyze_hemoglobin, analyze_glucose, analyze_cholesterol, explain_wbc
    
    analyses = {}
    risk_levels = []
    
    # Analyze each test
    if hemoglobin:
        analyses['hemoglobin'] = analyze_hemoglobin(hemoglobin, gender, age)
        risk_levels.append(analyses['hemoglobin']['risk_level'])
        logger.debug(f"Hemoglobin analysis: {analyses['hemoglobin']}")
    
    if wbc:
        analyses['wbc'] = explain_wbc(wbc)
        risk_levels.append('Low' if analyses['wbc']['status'] == 'normal' else 'Medium')
    
    if glucose:
        analyses['glucose'] = analyze_glucose(glucose)
        risk_levels.append(analyses['glucose']['risk_level'])
        logger.debug(f"Glucose analysis: {analyses['glucose']}")
    
    if cholesterol:
        analyses['cholesterol'] = analyze_cholesterol(cholesterol, hdl, ldl, triglycerides)
        risk_levels.append(analyses['cholesterol']['risk_level'])
        logger.debug(f"Cholesterol analysis: {analyses['cholesterol']}")
    
    # Calculate overall
    overall_risk = 'High' if 'High' in risk_levels else 'Medium' if 'Medium' in risk_levels else 'Low'
    overall_status = get_overall_status(risk_levels)
    
    logger.debug(f"Overall risk: {overall_risk}, status: {overall_status}")
    
    # Save to database
    report = LabReport.objects.create(
        name=name, age=age, gender=gender,
        hemoglobin=hemoglobin, glucose=glucose, cholesterol=cholesterol,
        hdl=hdl, ldl=ldl, triglycerides=triglycerides,
        wbc=wbc, platelets=platelets,
        risk_anemia=analyses.get('hemoglobin', {}).get('risk_level'),
        risk_diabetes=analyses.get('glucose', {}).get('risk_level'),
        risk_cardiac=analyses.get('cholesterol', {}).get('risk_level'),
        overall_risk=overall_risk
    )
    
    logger.debug(f"Report saved: ID {report.id}")
    
    # Build context
    context = {
        'report': report,
        'patient': {'name': name, 'age': age, 'gender': gender},
        'overall_status': overall_status,
        'hb': {
            'value': hemoglobin, 'unit': 'g/dL',
            'status': analyses['hemoglobin']['status'],
            'status_class': get_status_class(analyses['hemoglobin']['status']),
            'message': analyses['hemoglobin']['message'],
            'risk': analyses['hemoglobin']['risk_level'],
            'risk_class': get_risk_class(analyses['hemoglobin']['risk_level']),
            'reference_range': '13.8-17.2 (M), 12.1-15.1 (F)'
        } if hemoglobin else None,
        'glucose': {
            'value': glucose, 'unit': 'mg/dL',
            'status': analyses['glucose']['status'],
            'status_class': get_status_class(analyses['glucose']['status']),
            'message': analyses['glucose']['message'],
            'risk': analyses['glucose']['risk_level'],
            'risk_class': get_risk_class(analyses['glucose']['risk_level']),
            'reference_range': '70-100'
        } if glucose else None,
        'chol': {
            'value': cholesterol, 'unit': 'mg/dL',
            'status': analyses['cholesterol']['status'],
            'status_class': get_status_class(analyses['cholesterol']['status']),
            'message': analyses['cholesterol']['message'],
            'risk': analyses['cholesterol']['risk_level'],
            'risk_class': get_risk_class(analyses['cholesterol']['risk_level']),
            'reference_range': '<200',
            'ldl': ldl, 'hdl': hdl
        } if cholesterol else None,
        'wbc': {
            'value': wbc, 'unit': 'K/μL',
            'status': analyses.get('wbc', {}).get('status', 'Normal').capitalize(),
            'status_class': get_status_class(analyses.get('wbc', {}).get('status', 'normal')),
            'message': analyses.get('wbc', {}).get('message', ''),
            'reference_range': '4.5-11.0'
        } if wbc else None,
        'summary': {
            'total_tests': len([x for x in [hemoglobin, glucose, cholesterol, wbc] if x]),
            'abnormal_count': sum(1 for r in risk_levels if r != 'Low'),
            'categories_at_risk': sum(1 for r in risk_levels if r == 'High')
        },
        'recommendation': get_recommendation(analyses, overall_risk)
    }
    
    return render(request, "result.html", context)