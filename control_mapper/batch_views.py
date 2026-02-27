"""
Batch processing views for Excel file matching
"""
import os
import json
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
            # Process the file using NEW FLOW with auto_populate=False so user can Accept a match
            processor = BatchControlMatcher()
            process_result = processor.process_new_flow(
                temp_input_path,
                temp_output_path,
                auto_populate=False
            )
            
            output_path = process_result['output_path']
            matches_count = process_result.get('matches_count', 0)
            best_match_score = process_result.get('best_match_score', 0)
            matches_list = process_result.get('matches_list', [])
            input_control_description = process_result.get('input_control_description', '')
            
            # Save file to a more permanent location for download
            file_id = str(uuid.uuid4())
            
            # Ensure processed directory exists
            processed_dir = os.path.join(settings.MEDIA_ROOT, 'processed')
            os.makedirs(processed_dir, exist_ok=True)
            
            saved_file_path = os.path.join(processed_dir, f'{file_id}_{output_filename}')
            with open(output_path, 'rb') as f:
                file_content = f.read()
            with open(saved_file_path, 'wb') as f:
                f.write(file_content)
            
            # Save matches list so Accept can use control_id
            matches_json_path = os.path.join(processed_dir, f'{file_id}_matches.json')
            with open(matches_json_path, 'w') as f:
                json.dump(matches_list, f, indent=2)
            
            # Return matches for table listing; user must Accept one to populate Tab 3
            return JsonResponse({
                'success': True,
                'file_id': file_id,
                'matches_count': matches_count,
                'best_match_score': best_match_score,
                'matches': matches_list,
                'input_control_description': input_control_description,
                'download_url': f'/api/batch-download/{file_id}/',
                'filename': output_filename,
                'message': f'Found {matches_count} matches. Review the table below and click Accept on the match you want to use to populate Tab 3 (and Tab 4 row 7).'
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


@csrf_exempt
@require_http_methods(["POST"])
def accept_match(request):
    """
    Apply the user-accepted match to the file: populate Tab 4 row 7 and Tab 3 row 7 with that match.
    POST body: { "file_id": "...", "accepted_match_index": 0 }  (index 0-9)
    """
    try:
        import json as json_module
        data = json_module.loads(request.body)
        file_id = data.get('file_id')
        accepted_match_index = data.get('accepted_match_index', 0)
        
        if not file_id:
            return JsonResponse({'error': 'file_id is required'}, status=400)
        
        processed_dir = os.path.join(settings.MEDIA_ROOT, 'processed')
        matches_json_path = os.path.join(processed_dir, f'{file_id}_matches.json')
        
        if not os.path.exists(matches_json_path):
            return JsonResponse({'error': 'Matches data not found. Please run Find Best Match again.'}, status=404)
        
        with open(matches_json_path, 'r') as f:
            matches_list = json_module.load(f)
        
        if accepted_match_index < 0 or accepted_match_index >= len(matches_list):
            return JsonResponse({'error': 'Invalid match index'}, status=400)
        
        selected = matches_list[accepted_match_index]
        control_id = selected.get('control_id', '')
        tab2_row_index = selected.get('tab2_row_index')
        if tab2_row_index is not None and not isinstance(tab2_row_index, int):
            try:
                tab2_row_index = int(tab2_row_index)
            except (TypeError, ValueError):
                tab2_row_index = None
        if not control_id and tab2_row_index is None:
            return JsonResponse({'error': 'Selected match has no control_id or row index'}, status=400)
        
        # Find the saved Excel file
        matching_files = [f for f in os.listdir(processed_dir) if f.startswith(file_id + '_') and f.endswith('.xlsx')]
        if not matching_files:
            return JsonResponse({'error': 'Processed file not found'}, status=404)
        
        saved_file_path = os.path.join(processed_dir, matching_files[0])
        output_filename = matching_files[0].replace(f'{file_id}_', '')
        
        processor = BatchControlMatcher()
        result = processor.apply_accepted_match_to_file(
            saved_file_path, saved_file_path, control_id or '', tab2_row_index=tab2_row_index, selected_match=selected
        )
        
        return JsonResponse({
            'success': True,
            'download_url': f'/api/batch-download/{file_id}/',
            'filename': output_filename,
            'tab4_populated': result.get('tab4_populated', 0),
            'tab3_populated': result.get('tab3_populated', 0),
            'message': 'Tab 3 and Tab 4 row 7 have been populated with the accepted match. You can download the file now.'
        })
    except Exception as e:
        import traceback
        return JsonResponse({
            'error': str(e),
            'traceback': traceback.format_exc() if getattr(settings, 'DEBUG', False) else None
        }, status=400)


@csrf_exempt
@require_http_methods(["POST"])
def apply_accepted_matches(request):
    """
    Apply all accepted matches to the file and return download URL.
    POST body: { "file_id": "...", "accepted_match_indices": [0, 1, 3] }
    Populates Tab 3 and Tab 4: first accepted -> row 7, second -> row 8, etc.
    """
    try:
        import json as json_module
        data = json_module.loads(request.body)
        file_id = data.get('file_id')
        accepted_match_indices = data.get('accepted_match_indices', [])
        if not file_id:
            return JsonResponse({'error': 'file_id is required'}, status=400)
        if not accepted_match_indices:
            return JsonResponse({'error': 'Accept at least one match before downloading.'}, status=400)
        processed_dir = os.path.join(settings.MEDIA_ROOT, 'processed')
        matches_json_path = os.path.join(processed_dir, f'{file_id}_matches.json')
        if not os.path.exists(matches_json_path):
            return JsonResponse({'error': 'Matches data not found. Run Find Best Match Controls again.'}, status=404)
        with open(matches_json_path, 'r') as f:
            matches_list = json_module.load(f)
        indices = [int(x) for x in accepted_match_indices if isinstance(x, (int, float)) or (isinstance(x, str) and x.isdigit())]
        indices = [i for i in indices if 0 <= i < len(matches_list)]
        if not indices:
            return JsonResponse({'error': 'No valid accepted match indices.'}, status=400)
        matching_files = [f for f in os.listdir(processed_dir) if f.startswith(file_id + '_') and f.endswith('.xlsx')]
        if not matching_files:
            return JsonResponse({'error': 'Processed file not found'}, status=404)
        saved_file_path = os.path.join(processed_dir, matching_files[0])
        output_filename = matching_files[0].replace(f'{file_id}_', '')
        processor = BatchControlMatcher()
        result = processor.apply_accepted_matches_to_file(
            saved_file_path, saved_file_path, matches_list, indices
        )
        return JsonResponse({
            'success': True,
            'download_url': f'/api/batch-download/{file_id}/',
            'filename': output_filename,
            'tab4_populated': result.get('tab4_populated', 0),
            'tab3_populated': result.get('tab3_populated', 0),
            'rows_populated': result.get('rows_populated', 0),
            'message': f"Populated {result.get('rows_populated', 0)} row(s) in Tab 3 and Tab 4. You can download the file now."
        })
    except Exception as e:
        import traceback
        return JsonResponse({
            'error': str(e),
            'traceback': traceback.format_exc() if getattr(settings, 'DEBUG', False) else None
        }, status=400)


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
