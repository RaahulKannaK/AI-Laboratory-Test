"""
AI Engine - Professional Health Report Analysis
Provides comprehensive, patient-friendly medical explanations with clinical context
"""

def analyze_page(page_data, page_number):
    """
    Analyze a single page and return comprehensive explanation
    """
    analysis = {
        "page_number": page_number,
        "heading": page_data.get("heading", f"Page {page_number}"),
        "tests_found": [],
        "summary": "",
        "detailed_analysis": [],
        "clinical_context": "",
        "risk_assessment": {
            "level": "normal",  # normal, attention, concern, urgent
            "confidence": "high",
            "factors": []
        },
        "recommendations": [],
        "visual_summary": {}
    }

    findings = []
    
    # ================= COMPREHENSIVE TEST ANALYSIS =================

    # 🔬 Lymphocyte Analysis with Clinical Depth
    if "lymphocyte" in page_data:
        val = page_data["lymphocyte"]
        result = analyze_lymphocyte(val, page_data.get("total_wbc"), page_data.get("age"))
        findings.append(result)
        analysis["tests_found"].append("Lymphocyte Count")
        analysis["detailed_analysis"].append(result)

    # 🔬 Eosinophils Analysis with Clinical Depth
    if "eosinophils" in page_data:
        val = page_data["eosinophils"]
        result = analyze_eosinophils(val, page_data.get("symptoms", []))
        findings.append(result)
        analysis["tests_found"].append("Eosinophil Count")
        analysis["detailed_analysis"].append(result)

    # Add other existing tests with enhanced explanations...
    if "hemoglobin" in page_data:
        result = analyze_hemoglobin_enhanced(
            page_data["hemoglobin"], 
            page_data.get("gender", "unknown"),
            page_data.get("age")
        )
        findings.append(result)
        analysis["tests_found"].append("Hemoglobin")
        analysis["detailed_analysis"].append(result)

    # ================= INTELLIGENT RISK ASSESSMENT =================
    
    # Determine overall risk level based on findings
    abnormal_count = sum(1 for f in findings if f["status"] != "normal")
    critical_count = sum(1 for f in findings if f["severity"] == "critical")
    
    if critical_count > 0:
        analysis["risk_assessment"]["level"] = "urgent"
        analysis["risk_assessment"]["factors"].append("Critical values detected requiring immediate attention")
    elif abnormal_count > 1:
        analysis["risk_assessment"]["level"] = "concern"
        analysis["risk_assessment"]["factors"].append("Multiple values outside normal range")
    elif abnormal_count == 1:
        analysis["risk_assessment"]["level"] = "attention"
        analysis["risk_assessment"]["factors"].append("Single value requires monitoring")
    else:
        analysis["risk_assessment"]["level"] = "normal"
        analysis["risk_assessment"]["factors"].append("All values within healthy ranges")

    # ================= COMPREHENSIVE SUMMARY GENERATION =================

    analysis["summary"] = generate_page_summary(findings, analysis["risk_assessment"])
    analysis["clinical_context"] = generate_clinical_context(findings)
    analysis["recommendations"] = generate_recommendations(findings, analysis["risk_assessment"])
    analysis["visual_summary"] = create_visual_summary(findings)

    return analysis

# ================= LEGACY COMPATIBILITY FUNCTIONS =================

def analyze_hemoglobin(value, gender, age=None):
    """
    Legacy wrapper for analyze_hemoglobin_enhanced
    Maintains backward compatibility with existing code
    """
    return analyze_hemoglobin_enhanced(value, gender, age)


def analyze_glucose(value):
    """
    Analyze glucose/blood sugar levels
    """
    result = {
        "test_name": "Blood Sugar (Glucose)",
        "value": value,
        "unit": "mg/dL",
        "reference_range": "70-100",
        "status": "normal",
        "risk_level": "Low",
        "message": "",
        "what_to_do": ""
    }
    
    if value < 70:
        result["status"] = "low"
        result["risk_level"] = "Medium"
        result["message"] = f"Your blood sugar is {value}, which is low. You might feel shaky, sweaty, or confused."
        result["what_to_do"] = "Eat something sweet immediately (juice, candy) and see a doctor."
    elif value >= 126:
        result["status"] = "high"
        result["risk_level"] = "High"
        result["message"] = f"Your blood sugar is {value}, which is high. This suggests diabetes. High sugar can damage your eyes, kidneys, and nerves over time."
        result["what_to_do"] = "See a doctor immediately. You may need medication and lifestyle changes."
    elif value >= 100:
        result["status"] = "borderline"
        result["risk_level"] = "Medium"
        result["message"] = f"Your blood sugar is {value}, slightly high (pre-diabetes). Without changes, you may develop diabetes in the future."
        result["what_to_do"] = "Exercise 30 minutes daily, reduce sugar and rice intake, lose weight if needed."
    else:
        result["status"] = "normal"
        result["risk_level"] = "Low"
        result["message"] = f"Good! Your blood sugar {value} is normal. Your body is handling sugar well."
        result["what_to_do"] = "Continue healthy eating and regular exercise."
    
    return result


def analyze_cholesterol(total, ldl=None, hdl=None, triglycerides=None):
    """
    Analyze cholesterol levels and cardiovascular risk
    """
    result = {
        "test_name": "Cholesterol",
        "value": total,
        "unit": "mg/dL",
        "reference_range": "<200",
        "status": "normal",
        "risk_level": "Low",
        "message": "",
        "what_to_do": "",
        "ldl": ldl,
        "hdl": hdl,
        "triglycerides": triglycerides
    }
    
    messages = []
    status = "normal"
    risk = "Low"
    
    if total > 240:
        messages.append(f"Your total cholesterol ({total}) is high")
        status = "high"
        risk = "High"
    elif total > 200:
        messages.append(f"Your cholesterol ({total}) is borderline high")
        status = "borderline"
        risk = "Medium"
    else:
        messages.append(f"Your total cholesterol ({total}) is good")
    
    if ldl:
        if ldl > 160:
            messages.append(f"your bad cholesterol (LDL: {ldl}) is high")
            status = "high"
            risk = "High"
        elif ldl > 100:
            messages.append(f"your LDL ({ldl}) is slightly high")
            if risk == "Low":
                risk = "Medium"
    
    if hdl:
        if hdl < 40:
            messages.append(f"your good cholesterol (HDL: {hdl}) is low")
        elif hdl >= 60:
            messages.append(f"your HDL ({hdl}) is excellent")
    
    simple_msg = " ".join(messages)
    
    if status == "high":
        result["status"] = "high"
        result["risk_level"] = "High"
        result["message"] = f"{simple_msg}. High cholesterol can block your arteries and cause heart attacks."
        result["what_to_do"] = "Reduce oily foods, eat more vegetables, exercise daily. You may need cholesterol medicine."
    elif status == "borderline":
        result["status"] = "borderline"
        result["risk_level"] = "Medium"
        result["message"] = f"{simple_msg}. It's not dangerous yet, but should be monitored."
        result["what_to_do"] = "Improve diet and exercise. Retest in 6 months."
    else:
        result["status"] = "normal"
        result["risk_level"] = "Low"
        result["message"] = f"{simple_msg}. This is good for your heart."
        result["what_to_do"] = "Maintain your healthy lifestyle."
    
    return result


# Also ensure explain_wbc is available as analyze_wbc for compatibility
def explain_wbc(value):
    """Simple WBC explanation"""
    if value > 11.0:
        return {
            "test_name": "White Blood Cells",
            "value": value,
            "unit": "K/μL",
            "reference_range": "4.5-11.0",
            "status": "high",
            "risk_level": "Medium",
            "message": f"Your WBC is {value}, which is high. This usually means your body is fighting an infection.",
            "what_to_do": "If you have fever or feel sick, see a doctor. Otherwise, retest in a week.",
            "emoji": "🦠"
        }
    elif value < 4.5:
        return {
            "test_name": "White Blood Cells",
            "value": value,
            "unit": "K/μL",
            "reference_range": "4.5-11.0",
            "status": "low",
            "risk_level": "Medium",
            "message": f"Your WBC is {value}, which is low. This means your immune system might be weak.",
            "what_to_do": "Avoid sick people, eat healthy, and see a doctor to find the cause.",
            "emoji": "⚠️"
        }
    else:
        return {
            "test_name": "White Blood Cells",
            "value": value,
            "unit": "K/μL",
            "reference_range": "4.5-11.0",
            "status": "normal",
            "risk_level": "Low",
            "message": f"Your WBC {value} is normal. Your immune system is working well.",
            "what_to_do": "No action needed.",
            "emoji": "✅"
        }


def analyze_lymphocyte(value, total_wbc=None, age=None):
    """Analyze lymphocyte percentage - simplified for report view"""
    result = {
        "test_name": "Lymphocyte",
        "value": value,
        "unit": "%",
        "reference_range": "20-45",
        "status": "normal",
        "severity": "none",
        "interpretation": {},
        "next_steps": []
    }
    
    if value > 45:
        result["status"] = "high"
        result["severity"] = "moderate"
        result["interpretation"] = {
            "title": "Elevated Lymphocytes",
            "patient_friendly": f"Your lymphocyte level is {value}%, which is above the normal range of 20-45%.",
            "what_this_means": f"Lymphocytes are your immune system's specialized cells. At {value}%, your body may be fighting a recent viral infection or responding to stress. This is often temporary and resolves on its own."
        }
        result["next_steps"] = [
            "Monitor for any symptoms (fever, fatigue)",
            "Retest in 4-6 weeks if value remains elevated",
            "Consult doctor if accompanied by other symptoms"
        ]
        result["clinical_significance"] = {
            "reassurance": "Mildly elevated lymphocytes are rarely concerning in isolation. Often reflects recent viral exposure.",
            "common_causes": ["Viral infection", "Recent stress", "Recovery from illness", "Recent vaccination"]
        }
    elif value < 20:
        result["status"] = "low"
        result["severity"] = "moderate"
        result["interpretation"] = {
            "title": "Low Lymphocytes",
            "patient_friendly": f"Your lymphocyte level is {value}%, below the normal range of 20-45%.",
            "what_this_means": f"Low lymphocytes mean fewer immune defense cells. This can happen during bacterial infections, stress, or after steroid use. Usually temporary."
        }
        result["next_steps"] = [
            "Ensure adequate sleep (7-9 hours)",
            "Increase vitamin C and zinc rich foods",
            "Retest in 2-4 weeks"
        ]
    else:
        result["interpretation"] = {
            "title": "Normal Lymphocytes",
            "patient_friendly": f"Your lymphocyte level is {value}%, right in the healthy zone.",
            "what_this_means": "Your immune system's adaptive defense is well-balanced and ready to respond to threats."
        }
    
    return result


def analyze_eosinophils(value, symptoms=None):
    """Analyze eosinophil percentage - simplified for report view"""
    result = {
        "test_name": "Eosinophils",
        "value": value,
        "unit": "%",
        "reference_range": "0-6",
        "status": "normal",
        "severity": "none",
        "interpretation": {},
        "next_steps": []
    }
    
    if value > 6:
        result["status"] = "high"
        if value > 15:
            result["severity"] = "significant"
        else:
            result["severity"] = "mild"
        
        result["interpretation"] = {
            "title": "Elevated Eosinophils",
            "patient_friendly": f"Your eosinophil level is {value}%, above the normal range of 0-6%.",
            "what_this_means": "Eosinophils are your 'allergy detectives.' Elevated levels suggest your body is reacting to something - commonly seasonal allergies, dust, or pet dander. Usually benign and treatable."
        }
        result["next_steps"] = [
            "Consider allergy testing if you have symptoms (sneezing, itching)",
            "Review recent medications for reactions",
            "Antihistamines may help if allergy-related"
        ]
        result["clinical_significance"] = {
            "reassurance": "Eosinophil elevation is usually benign and treatable. Rarely serious unless >20% with other symptoms.",
            "common_causes": ["Seasonal allergies", "Dust mites", "Pet dander", "Asthma", "Recent medication reaction"]
        }
        result["allergy_assessment"] = {
            "likely_triggers": ["Pollen/hay fever", "Dust mites", "Pet dander", "Food sensitivities"]
        }
    else:
        result["interpretation"] = {
            "title": "Normal Eosinophils",
            "patient_friendly": f"Your eosinophil level is {value}%, within the healthy range.",
            "what_this_means": "Your allergy-defense cells are at baseline levels, indicating no active allergic response."
        }
    
    return result

def analyze_eosinophils(value, symptoms=None):
    """
    Comprehensive Eosinophil Analysis
    """
    normal_high = 6  # %
    
    result = {
        "test_name": "Eosinophil Count",
        "value": value,
        "unit": "%",
        "reference_range": "0-6%",
        "status": "normal",
        "severity": "none",
        "interpretation": {},
        "clinical_significance": {},
        "allergy_assessment": {},
        "next_steps": []
    }

    if value > 6:
        result["status"] = "high"
        
        if value > 15:
            result["severity"] = "significant"
            result["interpretation"] = {
                "title": "Elevated Eosinophils - Allergy/Parasite Response",
                "patient_friendly": f"Your eosinophil level is {value}%, notably above normal (0-6%).",
                "what_this_means": """
                Eosinophils are your body's 'allergy detectives.' They specialize in:
                • Fighting parasitic infections
                • Responding to allergic reactions
                • Managing asthma and skin conditions
                
                Elevated levels suggest your body is reacting to something it perceives as foreign or allergenic.
                """
            }
        else:
            result["severity"] = "mild"
            result["interpretation"] = {
                "title": "Mildly Elevated Eosinophils",
                "patient_friendly": f"Your eosinophil count is {value}%, slightly above the typical range.",
                "what_this_means": "This mild elevation commonly indicates seasonal allergies, a recent allergic reaction, or exposure to an irritant."
            }

        result["allergy_assessment"] = {
            "likely_triggers": [
                "Seasonal pollen (hay fever)",
                "Dust mites or pet dander",
                "Food sensitivities",
                "Recent medication reaction",
                "Asthma exacerbation"
            ],
            "parasite_consideration": "If you have traveled internationally or have digestive symptoms, mention this to your doctor"
        }
        
        result["clinical_significance"] = {
            "reassurance": """
            Eosinophil elevation is usually benign and treatable. 
            It rarely indicates serious disease unless extremely high (>20%) with other symptoms.
            """,
            "common_conditions": [
                "Allergic rhinitis (hay fever)",
                "Asthma",
                "Eczema or skin allergies",
                "Parasitic infection (less common in developed countries)"
            ]
        }
        
        result["next_steps"] = [
            "Consider allergy testing if you have symptoms (sneezing, itching, wheezing)",
            "Review recent medications for allergic reactions",
            "Monitor for digestive symptoms if parasite exposure possible",
            "Antihistamines may help if allergy-related (consult doctor)"
        ]
        
    else:
        result["status"] = "normal"
        result["interpretation"] = {
            "title": "Normal Eosinophil Count",
            "patient_friendly": f"Your eosinophil level is {value}%, within the healthy range.",
            "what_this_means": "Your allergy-defense cells are at baseline levels, indicating no active allergic or parasitic response."
        }

    return result


def generate_page_summary(findings, risk_assessment):
    """
    Generate a comprehensive, reassuring yet honest summary
    """
    total_tests = len(findings)
    abnormal_tests = [f for f in findings if f["status"] != "normal"]
    normal_tests = [f for f in findings if f["status"] == "normal"]
    
    summary_parts = []
    
    # Opening assessment
    risk_level = risk_assessment["level"]
    
    if risk_level == "normal":
        summary_parts.append("""
        📊 **ASSESSMENT: Healthy Profile**
        
        We've analyzed your blood work and found all values within healthy ranges. 
        This is a positive indicator that your immune system and blood chemistry 
        are functioning as expected. No immediate concerns identified.
        """)
    elif risk_level == "attention":
        summary_parts.append("""
        📊 **ASSESSMENT: Mild Variation Detected**
        
        Your results show one value slightly outside the typical range. 
        This is common and often temporary. Think of it like a single cloudy day 
        in an otherwise clear week - worth noting, but rarely indicative of 
        serious weather changes ahead.
        """)
    elif risk_level == "concern":
        summary_parts.append("""
        📊 **ASSESSMENT: Multiple Variations Noted**
        
        Several values show variations from typical ranges. While this warrants 
        attention and follow-up, it's important to understand that blood work 
        is a snapshot, not a complete picture. Many factors (recent illness, 
        stress, medications) can temporarily shift these numbers.
        """)
    
    # Detailed breakdown
    if normal_tests:
        summary_parts.append(f"\n✅ **Healthy Values ({len(normal_tests)}):** " + 
                           ", ".join([f["test_name"] for f in normal_tests]))
    
    if abnormal_tests:
        summary_parts.append(f"\n⚠️ **Values Requiring Attention ({len(abnormal_tests)}):**")
        for test in abnormal_tests:
            summary_parts.append(f"""
            • **{test['test_name']}**: {test['interpretation']['title']}
              {test['interpretation']['patient_friendly']}
            """)
    
    # Clinical perspective
    summary_parts.append(f"""
    \n🔍 **Clinical Perspective:**
    
    {generate_clinical_perspective(findings)}
    """)
    
    return "\n".join(summary_parts)


def generate_clinical_context(findings):
    """
    Provide broader medical context
    """
    contexts = []
    
    # Look for patterns
    lymphocyte_high = any(f["test_name"] == "Lymphocyte Count" and f["status"] == "high" for f in findings)
    eosinophil_high = any(f["test_name"] == "Eosinophil Count" and f["status"] == "high" for f in findings)
    
    if lymphocyte_high and eosinophil_high:
        contexts.append("""
        **Pattern Recognition**: Elevated lymphocytes alongside elevated eosinophils 
        often suggests an allergic response with concurrent immune activation, or 
        recovery from a viral illness with allergic component. This combination 
        is rarely serious but indicates your immune system is actively engaged.
        """)
    
    return "\n\n".join(contexts) if contexts else "No specific patterns requiring additional context."


def generate_recommendations(findings, risk_assessment):
    """
    Generate personalized, actionable recommendations
    """
    recommendations = []
    
    level = risk_assessment["level"]
    
    if level == "normal":
        recommendations.append({
            "priority": "maintenance",
            "action": "Continue current healthy lifestyle",
            "rationale": "Your markers indicate good immune function and metabolic health",
            "timeline": "Maintain habits, next routine check in 6-12 months"
        })
    elif level == "attention":
        recommendations.append({
            "priority": "monitoring",
            "action": "Lifestyle optimization and retest",
            "rationale": "Single abnormalities often resolve with basic health improvements",
            "timeline": "Retest in 4-6 weeks, focus on sleep and nutrition"
        })
    elif level in ["concern", "urgent"]:
        recommendations.append({
            "priority": "medical_follow_up",
            "action": "Schedule consultation with healthcare provider",
            "rationale": "Multiple abnormalities require professional correlation with symptoms and history",
            "timeline": "Within 1-2 weeks, sooner if symptoms present"
        })
    
    # Test-specific recommendations
    for finding in findings:
        if finding["status"] != "normal":
            recommendations.extend(finding.get("next_steps", []))
    
    return recommendations


def create_visual_summary(findings):
    """
    Create visual representation of results
    """
    visual = {
        "gauge_charts": [],
        "comparison_bars": []
    }
    
    for finding in findings:
        if "value" in finding:
            visual["gauge_charts"].append({
                "test": finding["test_name"],
                "value": finding["value"],
                "range": finding["reference_range"],
                "status": finding["status"],
                "color": "green" if finding["status"] == "normal" else "yellow" if finding["severity"] == "mild" else "orange"
            })
    
    return visual


def generate_overall_summary(page_analyses, ml_predictions=None):
    """
    Generate comprehensive final report summary
    """
    total_pages = len(page_analyses)
    all_findings = []
    risk_levels = []
    
    for page in page_analyses:
        all_findings.extend(page["detailed_analysis"])
        risk_levels.append(page["risk_assessment"]["level"])
    
    # Determine overall risk
    if "urgent" in risk_levels:
        overall_risk = "URGENT"
        risk_color = "🔴"
    elif "concern" in risk_levels:
        overall_risk = "MODERATE CONCERN"
        risk_color = "🟡"
    elif "attention" in risk_levels:
        overall_risk = "MILD ATTENTION"
        risk_color = "🟡"
    else:
        overall_risk = "HEALTHY"
        risk_color = "🟢"
    
    summary = f"""
    {'='*60}
    🏥 COMPREHENSIVE HEALTH ANALYSIS REPORT
    {'='*60}
    
    {risk_color} OVERALL STATUS: {overall_risk}
    
    📋 Report Overview:
    • Pages Analyzed: {total_pages}
    • Tests Reviewed: {len(all_findings)}
    • Analysis Date: {get_current_date()}
    
    🔬 Key Findings Summary:
    """
    
    # Categorize findings
    normal = [f for f in all_findings if f["status"] == "normal"]
    abnormal = [f for f in all_findings if f["status"] != "normal"]
    
    if normal:
        summary += f"\n✅ Healthy Results ({len(normal)}):\n"
        for f in normal:
            summary += f"   • {f['test_name']}: {f['value']}{f['unit']} ✓\n"
    
    if abnormal:
        summary += f"\n⚠️ Results Requiring Attention ({len(abnormal)}):\n"
        for f in abnormal:
            summary += f"   • {f['test_name']}: {f['value']}{f['unit']} ({f['status'].upper()})\n"
            summary += f"     → {f['interpretation']['title']}\n"
    
    # Add reassurance and next steps
    summary += f"""
    \n💡 Clinical Interpretation:
    
    {generate_clinical_perspective(all_findings)}
    
    🎯 Recommended Actions:
    """
    
    if overall_risk == "HEALTHY":
        summary += """
    1. Maintain your current healthy lifestyle
    2. Continue regular exercise and balanced nutrition
    3. Schedule routine follow-up in 6-12 months
    4. Keep up with preventive care (vaccinations, screenings)
        """
    elif overall_risk == "MILD ATTENTION":
        summary += """
    1. Implement lifestyle optimizations (sleep, diet, stress management)
    2. Retest in 4-6 weeks to confirm trends
    3. Monitor for any new symptoms
    4. Consult healthcare provider if values worsen or symptoms develop
        """
    else:
        summary += """
    1. Schedule appointment with healthcare provider within 1-2 weeks
    2. Bring this report and any symptom diary to appointment
    3. Do not panic - many factors affect blood work; correlation with symptoms is key
    4. Follow any immediate advice from your healthcare team
        """
    
    summary += f"""
    \n⚕️ Important Disclaimer:
    This analysis is generated by AI to help you understand your lab results. 
    It does not replace professional medical advice, diagnosis, or treatment. 
    Always consult with a qualified healthcare provider for interpretation 
    specific to your health history and symptoms.
    
    {'='*60}
    """
    
    return summary


def generate_clinical_perspective(findings):
    """
    Generate reassuring yet accurate clinical perspective
    """
    abnormal = [f for f in findings if f["status"] != "normal"]
    
    if not abnormal:
        return """
        Your blood work shows a healthy immune profile and metabolic balance. 
        All values fall within ranges associated with reduced risk of infection, 
        anemia, and metabolic disorders. This suggests your body is maintaining 
        homeostasis effectively - the mark of a well-functioning system.
        """
    
    # Analyze specific patterns
    perspectives = []
    
    for finding in abnormal:
        test_name = finding["test_name"]
        if "reassurance" in finding.get("clinical_significance", {}):
            perspectives.append(finding["clinical_significance"]["reassurance"])
    
    if perspectives:
        return " ".join(perspectives)
    
    return """
    While some values fall outside typical ranges, isolated lab abnormalities 
    often resolve spontaneously or with minor lifestyle adjustments. 
    The human body maintains remarkable adaptive capacity, and blood work 
    represents just one moment in your continuous physiological state.
    """


def get_current_date():
    from datetime import datetime
    return datetime.now().strftime("%B %d, %Y")


# ================= ENHANCED EXISTING TESTS =================

def analyze_hemoglobin_enhanced(value, gender, age):
    """Enhanced hemoglobin analysis with age considerations"""
    if gender.lower() == "male":
        low, high = 13.8, 17.2
    else:
        low, high = 12.1, 15.1
    
    result = {
        "test_name": "Hemoglobin",
        "value": value,
        "unit": "g/dL",
        "reference_range": f"{low}-{high}",
        "status": "normal",
        "severity": "none",
        "interpretation": {}
    }
    
    if value < low:
        result["status"] = "low"
        result["severity"] = "moderate" if value > (low - 2) else "significant"
        result["interpretation"] = {
            "title": "Below Normal Hemoglobin",
            "patient_friendly": f"Your hemoglobin is {value} g/dL, below the healthy range of {low}-{high}.",
            "what_this_means": f"""
            Hemoglobin carries oxygen in your blood. At {value}, your blood's 
            oxygen-carrying capacity is reduced by approximately {int((1 - value/low) * 100)}%. 
            
            This commonly causes:
            • Mild fatigue or reduced exercise tolerance
            • Occasional dizziness, especially when standing quickly
            • Feeling cold more easily
            
            Think of it like a delivery truck running at {int((value/low) * 100)}% capacity - 
            everything still gets delivered, but the system works harder.
            """
        }
        result["clinical_significance"] = {
            "likely_causes": ["Iron deficiency (most common)", "Recent blood loss", "Chronic disease", "B12/folate deficiency"],
            "reassurance": "Easily treatable with supplements and dietary changes in most cases"
        }
    # ... add high and normal cases similarly
    
    return result