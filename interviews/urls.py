from django.urls import path
from . import views

urlpatterns = [
    path("session/start/", views.start_session_view, name="start_session"),
    path("sessions/<uuid:session_id>/complete/", views.complete_session_view, name="complete_session"),
    path("transcribe/", views.transcribe_view, name="transcribe"),
    path("chat/", views.chat_view, name="chat"),
]
