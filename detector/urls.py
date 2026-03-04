"""
detector/urls.py
────────────────
URL patterns for the 'detector' application.
"""

from django.urls import path
from . import views

app_name = 'detector'

urlpatterns = [
    # Home page — shows form and result
    path('', views.predict_view, name='predict'),
]
