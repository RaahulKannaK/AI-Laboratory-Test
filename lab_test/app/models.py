from django.db import models

from django.db import models

class LabReport(models.Model):
    # Existing fields
    name = models.CharField(max_length=100)
    age = models.IntegerField(null=True, blank=True)
    gender = models.CharField(max_length=10, null=True, blank=True)
    
    # Existing lab values
    hemoglobin = models.FloatField(null=True, blank=True)
    glucose = models.FloatField(null=True, blank=True)
    hba1c = models.FloatField(null=True, blank=True)
    cholesterol = models.FloatField(null=True, blank=True)
    hdl = models.FloatField(null=True, blank=True)
    ldl = models.FloatField(null=True, blank=True)
    triglycerides = models.FloatField(null=True, blank=True)
    wbc = models.FloatField(null=True, blank=True)
    platelets = models.FloatField(null=True, blank=True)
    
    # NEW FIELDS - Add these
    lymphocyte = models.FloatField(null=True, blank=True)
    eosinophils = models.FloatField(null=True, blank=True)
    
    # Risk assessments
    risk_anemia = models.CharField(max_length=20, null=True, blank=True)
    risk_diabetes = models.CharField(max_length=20, null=True, blank=True)
    risk_cardiac = models.CharField(max_length=20, null=True, blank=True)
    overall_risk = models.CharField(max_length=20, default='Low')
    
    date = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.name} - {self.date}"
    
    
