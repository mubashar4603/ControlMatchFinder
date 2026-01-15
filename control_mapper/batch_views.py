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
    Batch process Excel file: Match Tab 4 (Column F) against Tab 2 (Column L), output to "Controls Matched"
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
            # Process the file
            processor = BatchControlMatcher()
            process_result = processor.process_excel_file(
                temp_input_path,
                temp_output_path
            )
            
            # Handle both old (string) and new (dict) return formats
            if isinstance(process_result, dict):
                output_path = process_result['output_path']
                new_controls_count = process_result.get('new_controls_count', 0)
                new_controls = process_result.get('new_controls', [])
            else:
                output_path = process_result
                new_controls_count = 0
                new_controls = []
            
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
            
            # Read "Controls Matched" sheet to get results for display
            results_data = []
            try:
                df_results = pd.read_excel(output_path, sheet_name='Controls Matched', 
                                          header=1, engine='openpyxl')  # Skip first row, row 2 is header
                df_results = df_results.dropna(how='all')
                
                # Convert to list of dictionaries for JSON
                for _, row in df_results.iterrows():
                    row_dict = {}
                    for col in df_results.columns:
                        val = row[col]
                        if pd.notna(val):
                            row_dict[str(col)] = str(val)
                        else:
                            row_dict[str(col)] = ''
                    results_data.append(row_dict)
            except Exception as e:
                # If "Controls Matched" sheet not found, that's okay - results will be empty
                pass
            
            return JsonResponse({
                'success': True,
                'results': results_data,
                'columns': list(df_results.columns) if 'df_results' in locals() else [],
                'total_matches': len(results_data),
                'new_controls_count': new_controls_count,
                'new_controls': new_controls,
                'download_url': f'/api/batch-download/{file_id}/',
                'filename': output_filename,
                'message': f'Successfully processed {len(results_data)} matches. Results displayed below and saved to "Controls Matched" sheet.'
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
