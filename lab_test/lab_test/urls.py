from django.contrib import admin
from django.urls import path
from django.conf import settings
from django.conf.urls.static import static

# Import all views
from app.views import (
    home, 
    history, 
    clear, 
    report_detail, 
    upload_and_extract,
    api_analyze,
    train_models_view,
    save_report_api  # NEW: Import the save report API
)

urlpatterns = [
    # Admin
    path('admin/', admin.site.urls),
    
    # Main pages
    path('', home, name='home'),
    path('history/', history, name='history'),
    path('clear/', clear, name='clear'),
    path('report/<int:report_id>/', report_detail, name='report_detail'),
    
    # API Endpoints (NEW FLOW)
    path('api/extract/', upload_and_extract, name='api_extract'),      # Step 1: Extract patient info + pages
    path('api/analyze/', api_analyze, name='api_analyze'),              # Step 2: ML analysis + simple explanations
    path('api/save-report/', save_report_api, name='api_save_report'), # Step 3: Save report & redirect to result
    path('api/train/', train_models_view, name='train_models'),        # Admin: Retrain ML models
]

# Media files (uploaded reports)
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)