"""
addiction_project/urls.py
─────────────────────────
Root URL configuration.
Delegates all traffic to the 'detector' app's URL patterns.
"""

from django.contrib import admin
from django.urls import path, include

urlpatterns = [
    path('admin/', admin.site.urls),
    # Include all URLs defined in detector/urls.py
    path('', include('detector.urls')),
]
