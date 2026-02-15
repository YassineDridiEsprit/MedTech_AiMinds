from django.urls import path
from . import views

urlpatterns = [
    path('', views.landing, name='landing'),
    path('dashboard/', views.dashboard, name='dashboard'),
    path('conversation/', views.conversation, name='conversation'),
    path('memory-explorer/', views.memory_explorer, name='memory_explorer'),
    path('evolution/', views.evolution, name='evolution'),
]
