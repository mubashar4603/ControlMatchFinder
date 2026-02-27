from django.urls import path
from . import views
from . import batch_views

urlpatterns = [
    path('', views.index, name='index'),
    path('api/upload/', views.upload_file, name='upload_file'),
    path('api/match/', views.find_match, name='find_match'),
    path('api/classify/', views.classify_control, name='classify_control'),  # Production-ready classification
    path('api/check-duplicate/', views.check_duplicate, name='check_duplicate'),  # Quick duplicate check
    path('api/files/', views.list_files, name='list_files'),
    path('api/files/<int:file_id>/', views.get_file_info, name='get_file_info'),
    path('api/batch-process/', batch_views.batch_process_file, name='batch_process_file'),
    path('api/accept-match/', batch_views.accept_match, name='accept_match'),
    path('api/apply-accepted-matches/', batch_views.apply_accepted_matches, name='apply_accepted_matches'),
    path('api/batch-download/<str:file_id>/', batch_views.batch_download_file, name='batch_download_file'),
]

