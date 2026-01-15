"""
Batch processing views for Excel file matching
"""
import os
import tempfile
import shutil
import uuid
import pandas as pd
import django.core.files.base
from django.http import JsonResponse, HttpResponse, Http404
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.core.files.storage import default_storage
from .batch_processor import BatchControlMatcher
import re 

@csrf_exempt
@require_http_methods(["POST"])
def batch_process_file(request):
    """
    NEW FLOW: Process control from Tab 4, cell F7 following Non-Financial Risk and Control Change Management requirements:
    1. Read control description from Tab 4, cell F7
    2. Match against Tab 2, column L (all controls)
    3. Display up to 10 best matches on Tab 4 (rows below F7)
    4. Auto-populate Tab 4 with control attributes from highest match
    5. Auto-populate Tab 3 with Risk Taxonomy attributes from highest match
    
    Returns JSON with results data and file download info
    """
    temp_dir = None
    try:
        if 'file' not in request.FILES:
            return JsonResponse({'error': 'No file provided'}, status=400)
        
        file = request.FILES['file']
        
        # Validate file extension
        if not file.name.endswith(('.xlsx', '.xls')):
            return JsonResponse({
                'error': 'Invalid file type. Only Excel files (.xlsx, .xls) are supported.'
            }, status=400)
        
        # Create temp directory for processing
        temp_dir = tempfile.mkdtemp()
        temp_input_path = os.path.join(temp_dir, file.name)
        temp_output_path = os.path.join(temp_dir, f"matched_{file.name}")
        
        # Save uploaded file
        with open(temp_input_path, 'wb+') as destination:
            for chunk in file.chunks():
                destination.write(chunk)
        
        # Generate output filename
        base_name = os.path.splitext(file.name)[0]
        output_filename = f'{base_name}_matched.xlsx'
        
        try:
            # Process the file using NEW FLOW (process_new_flow)
            processor = BatchControlMatcher()
            process_result = processor.process_new_flow(
                temp_input_path,
                temp_output_path
            )
            
            # Handle return format from new flow
            output_path = process_result['output_path']
            matches_count = process_result.get('matches_count', 0)
            best_match_score = process_result.get('best_match_score', 0)
            tab4_populated = process_result.get('tab4_populated', 0)
            tab3_populated = process_result.get('tab3_populated', 0)
            
            # Read output file for download
            with open(output_path, 'rb') as f:
                file_content = f.read()
            
            # Verify the file was modified (check file size or modification time)
            input_size = os.path.getsize(temp_input_path)
            output_size = os.path.getsize(output_path)
            
            # Save file to a more permanent location for download
            file_id = str(uuid.uuid4())
            
            # Ensure processed directory exists
            processed_dir = os.path.join(settings.MEDIA_ROOT, 'processed')
            os.makedirs(processed_dir, exist_ok=True)
            
            # Save file
            saved_file_path = os.path.join(processed_dir, f'{file_id}_{output_filename}')
            with open(saved_file_path, 'wb') as f:
                f.write(file_content)
            
            # For new flow, matches are written directly to Tab 4, so we don't need to read a separate sheet
            # Return success message with match information
            return JsonResponse({
                'success': True,
                'matches_count': matches_count,
                'best_match_score': best_match_score,
                'tab4_populated': tab4_populated,
                'tab3_populated': tab3_populated,
                'download_url': f'/api/batch-download/{file_id}/',
                'filename': output_filename,
                'message': f'Successfully processed control from Tab 4, cell F7. Found {matches_count} matches. Top 10 matches displayed on Tab 4 (rows below F7). Tab 4 and Tab 3 auto-populated with best match attributes.'
            })
            
        except Exception as e:
            import traceback
            return JsonResponse({
                'error': f'Error processing file: {str(e)}',
                'traceback': traceback.format_exc() if settings.DEBUG else None
            }, status=400)
            
    except Exception as e:
        return JsonResponse({
            'error': f'Upload failed: {str(e)}'
        }, status=500)
    finally:
        # Clean up temp files
        if temp_dir and os.path.exists(temp_dir):
            try:
                shutil.rmtree(temp_dir)
            except:
                pass


@require_http_methods(["GET"])
def batch_download_file(request, file_id):
    """
    Download processed Excel file
    """
    processed_dir = os.path.join(settings.MEDIA_ROOT, 'processed')
    
    if not os.path.exists(processed_dir):
        raise Http404("File not found")
    
    # Find matching file
    matching_files = []
    if os.path.exists(processed_dir):
        for f in os.listdir(processed_dir):
            if f.startswith(file_id + '_') and f.endswith('.xlsx'):
                matching_files.append(f)
    
    if not matching_files:
        raise Http404("File not found")
    
    file_path = os.path.join(processed_dir, matching_files[0])
    filename = matching_files[0].replace(f'{file_id}_', '')
    
    if not os.path.exists(file_path):
        raise Http404("File not found")
    
    with open(file_path, 'rb') as f:
        file_content = f.read()
    
    response = HttpResponse(
        file_content,
        content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    response['Content-Disposition'] = f'attachment; filename="{filename}"'
    
    return response
