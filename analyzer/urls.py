from django.urls import path
from . import views

urlpatterns = [
    path('', views.index, name='index'),
    path('upload/', views.upload_file, name='upload'),
    path('analyze-text/', views.analyze_text, name='analyze_text'),
    path('dashboard/<int:result_id>/', views.dashboard, name='dashboard'),
    path('download/<int:result_id>/', views.download_result, name='download'),
    path('history/', views.history, name='history'),
    path('delete/<int:result_id>/', views.delete_result, name='delete'),
]
