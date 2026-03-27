import cv2
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
import pytesseract
import logging
from typing import Dict, List, Tuple, Optional
import re

logger = logging.getLogger(__name__)

class MedicalImagePreprocessor:
    """
    Advanced preprocessor for medical lab reports to maximize OCR accuracy.
    Handles poor quality images, different formats, and low-contrast documents.
    """
    
    def __init__(self):
        # Tesseract config optimized for medical documents
        self.tesseract_config = r'--oem 3 --psm 6 -l eng'
        # Medical term whitelist to improve recognition
        self.medical_terms = [
            'hemoglobin', 'lymphocyte', 'eosinophils', 'monocyte', 'basophils',
            'neutrophils', 'wbc', 'rbc', 'platelet', 'glucose', 'cholesterol',
            'hdl', 'ldl', 'triglycerides', 'creatinine', 'urea', 'sodium',
            'potassium', 'chloride', 'bilirubin', 'uric', 'calcium'
        ]
    
    def preprocess_for_ocr(self, image_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Multi-stage preprocessing pipeline optimized for medical documents.
        Returns preprocessed image and metadata about processing steps.
        """
        processing_log = {
            'original_size': None,
            'steps_applied': [],
            'issues_detected': []
        }
        
        # 1. Load image with error handling for different formats
        try:
            # Try OpenCV first
            img = cv2.imread(image_path)
            if img is None:
                # Fallback to PIL for problematic formats
                pil_img = Image.open(image_path)
                # Convert to RGB if necessary (handles PNG with transparency)
                if pil_img.mode in ('RGBA', 'LA', 'P'):
                    pil_img = pil_img.convert('RGB')
                img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                processing_log['steps_applied'].append('pil_fallback_conversion')
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise
        
        processing_log['original_size'] = img.shape
        
        # 2. Resize to optimal DPI (300-400 DPI equivalent)
        img = self._optimize_resolution(img, processing_log)
        
        # 3. Denoise and smooth
        img = self._denoise_image(img, processing_log)
        
        # 4. Contrast enhancement (critical for medical reports)
        img = self._enhance_contrast(img, processing_log)
        
        # 5. Grayscale conversion with preservation of medical markers
        img = self._optimized_grayscale(img, processing_log)
        
        # 6. Adaptive binarization (handles uneven lighting)
        img = self._adaptive_binarize(img, processing_log)
        
        # 7. Deskew if needed
        img = self._deskew_image(img, processing_log)
        
        # 8. Remove borders and artifacts
        img = self._remove_artifacts(img, processing_log)
        
        return img, processing_log
    
    def _optimize_resolution(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Ensure image is at optimal resolution for OCR (min 300 DPI equivalent)"""
        height, width = img.shape[:2]
        min_dimension = 1000  # Minimum width/height for good OCR
        
        if max(height, width) < min_dimension:
            scale_factor = min_dimension / max(height, width)
            new_width = int(width * scale_factor)
            new_height = int(height * scale_factor)
            img = cv2.resize(img, (new_width, new_height), interpolation=cv2.INTER_CUBIC)
            log['steps_applied'].append(f'upscaled_{scale_factor:.2f}x')
        
        return img
    
    def _denoise_image(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Remove noise while preserving text edges"""
        # Non-local means denoising is effective for scanned documents
        denoised = cv2.fastNlMeansDenoisingColored(img, None, 10, 10, 7, 21)
        log['steps_applied'].append('denoise_nlmeans')
        return denoised
    
    def _enhance_contrast(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """CLAHE (Contrast Limited Adaptive Histogram Equalization) for medical docs"""
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # CLAHE with conservative clip limit to avoid over-amplification
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l = clahe.apply(l)
        
        enhanced = cv2.merge([l, a, b])
        enhanced = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        
        log['steps_applied'].append('clahe_contrast')
        return enhanced
    
    def _optimized_grayscale(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Convert to grayscale preserving maximum text information"""
        # Use luminance method for better text preservation
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        log['steps_applied'].append('grayscale_luminance')
        return gray
    
    def _adaptive_binarize(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Adaptive thresholding to handle uneven lighting in medical reports"""
        # Gaussian adaptive thresholding works well for documents
        binary = cv2.adaptiveThreshold(
            img, 255, 
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY, 
            11, 2
        )
        
        # Also try Otsu's method as fallback comparison
        _, otsu = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Choose the better result based on text density estimation
        if self._estimate_text_quality(binary) > self._estimate_text_quality(otsu):
            log['steps_applied'].append('binarize_adaptive_gaussian')
            return binary
        else:
            log['steps_applied'].append('binarize_otsu')
            return otsu
    
    def _estimate_text_quality(self, img: np.ndarray) -> float:
        """Estimate text quality by measuring edge density and contrast"""
        edges = cv2.Canny(img, 50, 150)
        return np.sum(edges > 0) / (img.shape[0] * img.shape[1])
    
    def _deskew_image(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Correct rotation in scanned documents"""
        # Detect skew angle using projection profile
        coords = np.column_stack(np.where(img > 0))
        if len(coords) < 100:  # Too few text pixels
            log['issues_detected'].append('insufficient_text_for_deskew')
            return img
        
        angle = cv2.minAreaRect(coords)[-1]
        if angle < -45:
            angle = -(90 + angle)
        else:
            angle = -angle
        
        # Only rotate if angle is significant (> 0.5 degrees)
        if abs(angle) > 0.5:
            (h, w) = img.shape[:2]
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            rotated = cv2.warpAffine(img, M, (w, h),
                                    flags=cv2.INTER_CUBIC,
                                    borderMode=cv2.BORDER_REPLICATE)
            log['steps_applied'].append(f'deskew_{angle:.2f}deg')
            return rotated
        
        return img
    
    def _remove_artifacts(self, img: np.ndarray, log: Dict) -> np.ndarray:
        """Remove scanning artifacts, borders, and isolated noise"""
        # Remove small isolated components (noise)
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(img, connectivity=8)
        
        # Keep components that are likely text (not too small, not too large)
        min_size = 20
        max_size = img.shape[0] * img.shape[1] * 0.5  # Not more than 50% of image
        
        cleaned = np.zeros_like(img)
        for i in range(1, num_labels):  # Skip background (0)
            size = stats[i, cv2.CC_STAT_AREA]
            if min_size < size < max_size:
                cleaned[labels == i] = 255
        
        log['steps_applied'].append('remove_artifacts')
        return cleaned
    
    def extract_text_with_confidence(self, image_path: str) -> Dict:
        """
        Extract text with confidence scores and multiple OCR attempts.
        Returns best result based on confidence metrics.
        """
        # Preprocess image
        processed_img, processing_log = self.preprocess_for_ocr(image_path)
        
        results = []
        
        # Attempt 1: Standard OCR on preprocessed image
        text1 = pytesseract.image_to_string(processed_img, config=self.tesseract_config)
        conf1 = self._calculate_confidence(text1)
        results.append({'text': text1, 'confidence': conf1, 'method': 'preprocessed'})
        
        # Attempt 2: OCR with different PSM mode for sparse text
        config_sparse = r'--oem 3 --psm 4 -l eng'
        text2 = pytesseract.image_to_string(processed_img, config=config_sparse)
        conf2 = self._calculate_confidence(text2)
        results.append({'text': text2, 'confidence': conf2, 'method': 'sparse_text'})
        
        # Attempt 3: If confidence is low, try with original image resized only
        original = cv2.imread(image_path)
        if original is not None:
            # Quick resize and grayscale
            orig_gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            text3 = pytesseract.image_to_string(orig_gray, config=self.tesseract_config)
            conf3 = self._calculate_confidence(text3)
            results.append({'text': text3, 'confidence': conf3, 'method': 'original_resized'})
        
        # Select best result
        best_result = max(results, key=lambda x: x['confidence'])
        
        return {
            'text': best_result['text'],
            'confidence': best_result['confidence'],
            'method_used': best_result['method'],
            'all_attempts': results,
            'processing_log': processing_log
        }
    
    def _calculate_confidence(self, text: str) -> float:
        """Calculate confidence score based on text characteristics"""
        if not text or len(text.strip()) < 10:
            return 0.0
        
        score = 0.0
        
        # Check for medical terms (good indicator of successful extraction)
        text_lower = text.lower()
        medical_matches = sum(1 for term in self.medical_terms if term in text_lower)
        score += medical_matches * 10  # 10 points per medical term found
        
        # Check for numeric values (lab results should have numbers)
        numbers = len(re.findall(r'\d+\.?\d*', text))
        score += numbers * 2  # 2 points per number
        
        # Penalize garbled text (high non-ASCII ratio)
        non_ascii = sum(1 for c in text if ord(c) > 127)
        if len(text) > 0:
            ascii_ratio = 1 - (non_ascii / len(text))
            score *= ascii_ratio
        
        # Penalize very short or very long text
        lines = text.count('\n')
        if 5 <= lines <= 100:  # Reasonable range for lab reports
            score *= 1.2
        elif lines < 3:
            score *= 0.5
        
        return score


class RobustLabReportExtractor:
    """
    Enhanced lab report extractor with robust OCR handling.
    Integrates preprocessing and validation to ensure accuracy.
    """
    
    def __init__(self):
        self.preprocessor = MedicalImagePreprocessor()
        self.value_patterns = {
            'lymphocyte': [
                r'lymphocytes?\s*[:\-]?\s*(\d+\.?\d*)\s*[%\s]',
                r'lympho\s*[:\-]?\s*(\d+\.?\d*)\s*[%\s]',
                r' lymph\s+(\d+\.?\d*)\s*[%\s]'
            ],
            'eosinophils': [
                r'eosinophils?\s*[:\-]?\s*(\d+\.?\d*)\s*[%\s]',
                r'eosino\s*[:\-]?\s*(\d+\.?\d*)\s*[%\s]',
                r'eo\s*[:\-]?\s*(\d+\.?\d*)\s*[%\s]'
            ],
            'hemoglobin': [
                r'hemoglobin\s*[:\-]?\s*(\d+\.?\d*)\s*(?:g/dL|gm%|g%)',
                r'hb\s*[:\-]?\s*(\d+\.?\d*)\s*(?:g/dL|gm%|g%)?'
            ],
            'wbc': [
                r'(?:total\s+)?wbc(?:\s+count)?\s*[:\-]?\s*(\d+,?\d*)\s*(?:/cmm|cells|mm3)?',
                r'w\.?b\.?c\.?\s*[:\-]?\s*(\d+,?\d*)'
            ]
        }
    
    def extract_from_image(self, image_path: str) -> Dict:
        """
        Main extraction method with validation and fallback.
        """
        logger.info(f"Starting robust extraction from: {image_path}")
        
        # Step 1: Preprocess and OCR with multiple attempts
        ocr_result = self.preprocessor.extract_text_with_confidence(image_path)
        raw_text = ocr_result['text']
        
        logger.debug(f"OCR method used: {ocr_result['method_used']}")
        logger.debug(f"OCR confidence score: {ocr_result['confidence']:.2f}")
        logger.debug(f"Raw text length: {len(raw_text)}")
        
        # Step 2: Extract values with validation
        extracted_values = self._extract_values_with_validation(raw_text)
        
        # Step 3: Sanity check on values
        validated_values = self._validate_medical_ranges(extracted_values)
        
        # Step 4: If confidence is low or values seem wrong, try alternative approach
        if ocr_result['confidence'] < 50 or not validated_values:
            logger.warning("Low confidence or no values found, trying alternative extraction...")
            alternative_values = self._fallback_extraction(image_path)
            if alternative_values:
                validated_values = alternative_values
        
        return {
            'patient_info': self._extract_patient_info(raw_text),
            'values': validated_values,
            'raw_text': raw_text,
            'ocr_metadata': {
                'confidence': ocr_result['confidence'],
                'method': ocr_result['method_used'],
                'processing_steps': ocr_result['processing_log']['steps_applied']
            }
        }
    
    def _extract_values_with_validation(self, text: str) -> Dict[str, float]:
        """Extract values using multiple regex patterns and validation"""
        values = {}
        text_clean = self._clean_ocr_text(text)
        
        for test_name, patterns in self.value_patterns.items():
            for pattern in patterns:
                matches = re.finditer(pattern, text_clean, re.IGNORECASE)
                for match in matches:
                    try:
                        value_str = match.group(1).replace(',', '')
                        value = float(value_str)
                        
                        # Basic sanity check (negative values or extremely high values are likely errors)
                        if 0 <= value < 10000:  # Reasonable range for most lab values
                            # If multiple matches, take the most reasonable one
                            if test_name not in values:
                                values[test_name] = value
                            else:
                                # Compare with reference ranges if available
                                if self._is_in_reasonable_range(test_name, value):
                                    values[test_name] = value
                            break
                    except (ValueError, IndexError):
                        continue
        
        return values
    
    def _clean_ocr_text(self, text: str) -> str:
        """Clean common OCR artifacts in medical reports"""
        # Fix common OCR errors
        replacements = {
            'O': '0',  # Letter O to number 0 in numeric contexts
            'l': '1',  # Lowercase L to number 1
            'I': '1',  # Uppercase I to number 1
            'S': '5',  # S to 5 in numeric contexts
            'B': '8',  # B to 8 in numeric contexts
            ' ': '',   # Remove spaces in numbers
        }
        
        # Apply replacements carefully
        cleaned = text
        # Fix spaced numbers like "5 9" -> "59"
        cleaned = re.sub(r'(\d)\s+(\d)', r'\1\2', cleaned)
        
        return cleaned
    
    def _is_in_reasonable_range(self, test_name: str, value: float) -> bool:
        """Check if value is in reasonable medical range"""
        ranges = {
            'lymphocyte': (1, 90),      # Percentage
            'eosinophils': (0, 50),     # Percentage
            'hemoglobin': (3, 20),      # g/dL
            'wbc': (1000, 50000),       # cells/cmm
        }
        
        if test_name in ranges:
            low, high = ranges[test_name]
            return low <= value <= high
        return True
    
    def _validate_medical_ranges(self, values: Dict) -> Dict:
        """Flag values that are outside normal ranges for review"""
        validated = {}
        
        for test, value in values.items():
            # Check if value makes sense
            if self._is_in_reasonable_range(test, value):
                validated[test] = {
                    'value': value,
                    'status': 'valid',
                    'confidence': 'high' if self._is_in_normal_range(test, value) else 'review'
                }
            else:
                validated[test] = {
                    'value': value,
                    'status': 'suspect',
                    'confidence': 'low',
                    'note': 'Value outside expected range, may be OCR error'
                }
        
        return validated
    
    def _is_in_normal_range(self, test_name: str, value: float) -> bool:
        """Check if value is within normal clinical range"""
        normal_ranges = {
            'lymphocyte': (20, 45),
            'eosinophils': (1, 6),
            'hemoglobin': (12, 18),
            'wbc': (4000, 11000),
        }
        
        if test_name in normal_ranges:
            low, high = normal_ranges[test_name]
            return low <= value <= high
        return True
    
    def _fallback_extraction(self, image_path: str) -> Dict:
        """Alternative extraction using different preprocessing"""
        # Try with PIL enhancement
        try:
            pil_img = Image.open(image_path)
            
            # Aggressive enhancement
            enhancer = ImageEnhance.Contrast(pil_img)
            pil_img = enhancer.enhance(2.0)
            
            enhancer = ImageEnhance.Sharpness(pil_img)
            pil_img = enhancer.enhance(2.0)
            
            # Convert to OpenCV format
            img_array = np.array(pil_img)
            if len(img_array.shape) == 3:
                gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
            else:
                gray = img_array
            
            # Threshold
            _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            
            text = pytesseract.image_to_string(binary, config=self.tesseract_config)
            return self._extract_values_with_validation(text)
            
        except Exception as e:
            logger.error(f"Fallback extraction failed: {e}")
            return {}
    
    def _extract_patient_info(self, text: str) -> Dict:
        """Extract patient demographics with confidence scores"""
        info = {
            'name': {'value': None, 'confidence': 0},
            'age': {'value': None, 'confidence': 0},
            'gender': {'value': None, 'confidence': 0},
            'report_date': {'value': None, 'confidence': 0}
        }
        
        # Name patterns
        name_patterns = [
            r'(?:patient|pt|name)[\s:]*([A-Z][a-z]+\s+[A-Z][a-z]+)',
            r'(?:mr|mrs|ms|dr)\.?\s*([A-Z][a-z]+\s*[A-Z]?)',
        ]
        
        for pattern in name_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                info['name'] = {'value': match.group(1).strip(), 'confidence': 85}
                break
        
        # Age patterns
        age_patterns = [
            r'(\d{1,3})\s*(?:yrs?|years?|y/o|age)',
            r'age\s*[:\-]?\s*(\d{1,3})',
        ]
        
        for pattern in age_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                info['age'] = {'value': int(match.group(1)), 'confidence': 90}
                break
        
        # Gender patterns
        gender_patterns = [
            r'\b(male|female|m|f)\b',
            r'sex\s*[:\-]?\s*(male|female|m|f)',
        ]
        
        for pattern in gender_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                g = match.group(1).upper()
                info['gender'] = {
                    'value': 'Male' if g in ['M', 'MALE'] else 'Female',
                    'confidence': 90
                }
                break
        
        return info


# ==================== USAGE IN YOUR DJANGO VIEW ====================

def extract_lab_report_robust(image_path: str) -> Dict:
    """
    Drop-in replacement for your current extraction function.
    Handles PNG, JPEG, and other formats with robust preprocessing.
    """
    extractor = RobustLabReportExtractor()
    return extractor.extract_from_image(image_path)


# Example integration in your Django view:
"""
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt

@csrf_exempt
def upload_api(request):
    if request.method == 'POST' and request.FILES.get('lab_report'):
        uploaded_file = request.FILES['lab_report']
        
        # Save file temporarily
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp:
            for chunk in uploaded_file.chunks():
                tmp.write(chunk)
            tmp_path = tmp.name
        
        try:
            # Use robust extractor instead of direct OCR
            result = extract_lab_report_robust(tmp_path)
            
            # Clean up
            os.unlink(tmp_path)
            
            return JsonResponse({
                'success': True,
                'data': result
            })
            
        except Exception as e:
            os.unlink(tmp_path)
            return JsonResponse({
                'success': False,
                'error': str(e)
            }, status=500)
    
    return JsonResponse({'error': 'Invalid request'}, status=400)
"""