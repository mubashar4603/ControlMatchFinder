import json
import os
import numpy as np
from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_http_methods
from django.conf import settings
from django.db import transaction
from .models import ControlFile, ControlMatch, ControlRecord
from .services import ControlMatcher
from .utils import map_excel_row_to_control_record, get_excel_sheet_names, find_best_sheet_name
import pandas as pd
import re


def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization"""
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    return obj


# Global matcher instance (in production, use caching or session-based storage)
matcher_cache = {}


def index(request):
    """Main single-page application view"""
    return render(request, 'control_mapper/index.html')


@csrf_exempt
@require_http_methods(["POST"])
def upload_file(request):
    """Handle control file upload"""
    try:
        if 'file' not in request.FILES:
            return JsonResponse({'error': 'No file provided'}, status=400)
        
        file = request.FILES['file']
        requested_sheet_name = request.POST.get('sheet_name', '').strip()
        
        # Validate file extension
        allowed_extensions = ['.xlsx', '.xls', '.csv']
        file_ext = os.path.splitext(file.name)[1].lower()
        
        if file_ext not in allowed_extensions:
            return JsonResponse({
                'error': f'Invalid file type. Allowed: {", ".join(allowed_extensions)}'
            }, status=400)
        
        # Save file temporarily to detect sheet names
        control_file = ControlFile.objects.create(
            name=file.name,
            file=file,
            sheet_name=''  # Will be set after detection
        )
        
        # Load and process file
        file_path = control_file.file.path
        
        try:
            # Load the Excel/CSV file
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
                sheet_name = ''
            else:
                # Detect available sheets and find the best one
                available_sheets = get_excel_sheet_names(file_path)
                
                if requested_sheet_name:
                    # Try the requested sheet name
                    if requested_sheet_name in available_sheets:
                        sheet_name = requested_sheet_name
                    else:
                        # Return error with available sheets
                        return JsonResponse({
                            'error': f'Sheet "{requested_sheet_name}" not found.',
                            'available_sheets': available_sheets,
                            'suggestion': 'Please use one of the available sheet names'
                        }, status=400)
                else:
                    # Auto-detect the best sheet
                    sheet_name = find_best_sheet_name(file_path)
                
                # Update the control_file with the detected sheet name
                control_file.sheet_name = sheet_name
                control_file.save()
                
                # Load the Excel file with the correct sheet
                # Skip first row (header=1 means row 2 in Excel is the header row)
                df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl', header=1)
            
            # Remove completely empty rows
            df = df.dropna(how='all')
            
            # Debug: Check what columns we have
            if settings.DEBUG:
                print(f"DataFrame columns: {df.columns.tolist()}")
                print(f"DataFrame shape: {df.shape}")
            
            # Store control records in database
            control_records = []
            skipped_count = 0
            
            # Debug: Print column names to help diagnose
            if settings.DEBUG:
                print(f"Columns in DataFrame: {list(df.columns)}")
            
            for idx, row in df.iterrows():
                # Get Control Description first (this is required for matching)
                control_description = None
                for col in df.columns:
                    col_str = str(col).strip()
                    col_lower = col_str.lower()
                    if 'control description' in col_lower or 'description' in col_lower:
                        desc_val = row.get(col, '')
                        if pd.notna(desc_val) and str(desc_val).strip():
                            control_description = str(desc_val).strip()
                            break
                
                # Skip if no Control Description (this is the key field for matching)
                if not control_description or len(control_description) < 10:
                    skipped_count += 1
                    continue
                
                # Get Control ID - try multiple methods (optional, will generate if missing)
                control_id = None
                
                # Method 1: Direct column name match
                for col in df.columns:
                    col_str = str(col).strip()
                    if col_str == 'Control ID':
                        val = row.get(col, '')
                        if pd.notna(val):
                            control_id = str(val).strip()
                            if control_id and control_id.lower() not in ['nan', 'none', '']:
                                break
                
                # Method 2: Case-insensitive search
                if not control_id or control_id.lower() in ['nan', 'none', '']:
                    for col in df.columns:
                        col_str = str(col).strip()
                        col_lower = col_str.lower()
                        # Check for variations: "control id", "controlid", "control_id"
                        if 'control id' in col_lower or 'controlid' == col_lower.replace(' ', '').replace('_', ''):
                            val = row.get(col, '')
                            if pd.notna(val):
                                control_id = str(val).strip()
                                if control_id and control_id.lower() not in ['nan', 'none', '']:
                                    break
                
                # Generate Control ID if missing (use row number + file ID)
                if not control_id or control_id.lower() in ['nan', 'none', '']:
                    control_id = f"AUTO-{control_file.id}-{int(idx) + 2}"
                
                try:
                    # Row number: header is at row 2, data starts at row 3, so idx+3
                    # (idx is 0-indexed DataFrame index, Excel rows are 1-indexed)
                    record_data = map_excel_row_to_control_record(row, int(idx) + 3)
                    record_data['control_file'] = control_file
                    # Ensure control_id is set
                    record_data['control_id'] = control_id
                    # Ensure control_description is set (most important field)
                    if control_description and not record_data.get('control_description'):
                        record_data['control_description'] = control_description
                    control_records.append(ControlRecord(**record_data))
                except Exception as e:
                    if settings.DEBUG:
                        print(f"Error creating record for row {idx}: {str(e)}")
                        import traceback
                        traceback.print_exc()
                    skipped_count += 1
                    continue
            
            # Check if we have any records to save
            if not control_records:
                # Try to find Control Description column for better error message
                desc_cols = [str(col) for col in df.columns if 'description' in str(col).lower() or 'control description' in str(col).lower()]
                return JsonResponse({
                    'error': f'No valid control records found. Skipped {skipped_count} rows. Please check that "Control Description" column exists and contains data.',
                    'columns_found': df.columns.tolist()[:20],  # Show first 20 columns
                    'total_rows': len(df),
                    'description_columns_found': desc_cols,
                    'hint': 'The system requires a "Control Description" column with text content for matching.'
                }, status=400)
            
            # Bulk create control records
            try:
                with transaction.atomic():
                    created_count = ControlRecord.objects.bulk_create(control_records, ignore_conflicts=True)
                    # bulk_create returns a list, but with ignore_conflicts=True it returns the count
                    # Let's check the actual count in DB
                    actual_count = ControlRecord.objects.filter(control_file=control_file).count()
            except Exception as e:
                return JsonResponse({
                    'error': f'Error saving controls to database: {str(e)}',
                    'records_prepared': len(control_records)
                }, status=400)
            
            # Verify controls were saved
            actual_count = ControlRecord.objects.filter(control_file=control_file).count()
            if actual_count == 0:
                return JsonResponse({
                    'error': 'Controls were processed but not saved to database. Please check the data format.',
                    'records_prepared': len(control_records),
                    'columns_found': df.columns.tolist()
                }, status=400)
            
            # Build similarity index for matching
            try:
                matcher = ControlMatcher()
                matcher.load_controls_from_db(control_file.id)
                matcher.build_similarity_index()
                
                # Cache matcher instance
                matcher_cache[str(control_file.id)] = matcher
            except Exception as e:
                # If matching fails, still return success but warn
                return JsonResponse({
                    'success': True,
                    'file_id': control_file.id,
                    'file_name': control_file.name,
                    'row_count': actual_count,
                    'columns': df.columns.tolist(),
                    'message': f'Successfully loaded {actual_count} controls into database, but indexing failed: {str(e)}',
                    'warning': 'Matching may not work until indexing is fixed'
                })
            
            # Get column names for display
            columns = df.columns.tolist()
            
            return JsonResponse({
                'success': True,
                'file_id': control_file.id,
                'file_name': control_file.name,
                'row_count': actual_count,
                'columns': columns,
                'message': f'Successfully loaded {actual_count} controls into database'
            })
            
        except Exception as e:
            control_file.delete()
            import traceback
            return JsonResponse({
                'error': f'Error processing file: {str(e)}',
                'traceback': traceback.format_exc() if settings.DEBUG else None
            }, status=400)
            
    except Exception as e:
        return JsonResponse({
            'error': f'Upload failed: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def find_match(request):
    """Find best matching control for a given description"""
    try:
        data = json.loads(request.body)
        file_id = data.get('file_id')
        description = data.get('description', '').strip()
        top_n = int(data.get('top_n', 5))
        
        if not file_id:
            return JsonResponse({'error': 'file_id is required'}, status=400)
        
        if not description:
            return JsonResponse({'error': 'description is required'}, status=400)
        
        # Get matcher from cache
        matcher = matcher_cache.get(str(file_id))
        
        if matcher is None:
            # Try to reload from database
            try:
                control_file = ControlFile.objects.get(id=file_id)
                matcher = ControlMatcher()
                matcher.load_controls_from_db(control_file.id)
                matcher.build_similarity_index()
                matcher_cache[str(file_id)] = matcher
            except ControlFile.DoesNotExist:
                return JsonResponse({'error': 'File not found'}, status=404)
            except Exception as e:
                return JsonResponse({'error': f'Error loading file: {str(e)}'}, status=500)
        
        # Get system status (for debugging)
        system_status = matcher.get_system_status()
        
        # Find matches
        matches = matcher.find_best_match(description, top_n=top_n)
        
        if not matches:
            return JsonResponse({
                'matches': [],
                'message': 'No matches found above similarity threshold',
                'system_status': system_status  # Include status for debugging
            })
        
        # Save best match to database
        best_match = matches[0]
        matched_control = None
        control_record_id = best_match.get('control_record_id')
        if control_record_id:
            try:
                # Convert numpy int64 to Python int if needed
                record_id = int(control_record_id) if isinstance(control_record_id, (np.integer, np.int64)) else control_record_id
                matched_control = ControlRecord.objects.get(id=record_id)
            except ControlRecord.DoesNotExist:
                pass
        
        # Convert numpy types to native Python types for JSON serialization
        match_details_clean = convert_numpy_types(best_match.copy())
        matches_clean = [convert_numpy_types(match.copy()) for match in matches]
        best_match_clean = convert_numpy_types(best_match.copy())
        
        ControlMatch.objects.create(
            control_file_id=file_id,
            matched_control=matched_control,
            input_description=description,
            control_id_string=str(best_match.get('control_id', '')),
            matched_control_name=best_match.get('control_name', ''),
            matched_description=best_match.get('description', ''),
            similarity_score=float(best_match.get('similarity_score', 0)),
            match_details=match_details_clean
        )
        
        return JsonResponse({
            'matches': matches_clean,
            'best_match': best_match_clean,
            'system_status': system_status  # Include status to show if transformers are being used
        })
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({
            'error': f'Match failed: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def classify_control(request):
    """
    Production-ready endpoint to classify a new control as "existing" or "new".
    This is the main endpoint for determining if a control is a duplicate.
    """
    try:
        data = json.loads(request.body)
        file_id = data.get('file_id')
        description = data.get('description', '').strip()
        
        if not file_id:
            return JsonResponse({'error': 'file_id is required'}, status=400)
        
        if not description:
            return JsonResponse({'error': 'description is required'}, status=400)
        
        # Get matcher from cache
        matcher = matcher_cache.get(str(file_id))
        
        if matcher is None:
            # Try to reload from database
            try:
                control_file = ControlFile.objects.get(id=file_id)
                matcher = ControlMatcher()
                matcher.load_controls_from_db(control_file.id)
                matcher.build_similarity_index()
                matcher_cache[str(file_id)] = matcher
            except ControlFile.DoesNotExist:
                return JsonResponse({'error': 'File not found'}, status=404)
            except Exception as e:
                return JsonResponse({'error': f'Error loading file: {str(e)}'}, status=500)
        
        # Classify the control
        classification = matcher.classify_control(description)
        
        # Convert numpy types and remove enum objects for JSON serialization
        classification_clean = convert_numpy_types(classification.copy())
        
        # Remove enum objects (keep only string values)
        if 'status_enum' in classification_clean:
            del classification_clean['status_enum']
        
        # Clean best_match if present
        if classification_clean.get('best_match'):
            classification_clean['best_match'] = convert_numpy_types(classification_clean['best_match'])
        
        # Clean all_matches if present
        if classification_clean.get('all_matches'):
            classification_clean['all_matches'] = [
                convert_numpy_types(match) for match in classification_clean['all_matches']
            ]
        
        return JsonResponse(classification_clean)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({
            'error': f'Classification failed: {str(e)}'
        }, status=500)


@csrf_exempt
@require_http_methods(["POST"])
def check_duplicate(request):
    """
    Quick duplicate check endpoint - faster than full classification.
    """
    try:
        data = json.loads(request.body)
        file_id = data.get('file_id')
        description = data.get('description', '').strip()
        
        if not file_id:
            return JsonResponse({'error': 'file_id is required'}, status=400)
        
        if not description:
            return JsonResponse({'error': 'description is required'}, status=400)
        
        # Get matcher from cache
        matcher = matcher_cache.get(str(file_id))
        
        if matcher is None:
            try:
                control_file = ControlFile.objects.get(id=file_id)
                matcher = ControlMatcher()
                matcher.load_controls_from_db(control_file.id)
                matcher.build_similarity_index()
                matcher_cache[str(file_id)] = matcher
            except ControlFile.DoesNotExist:
                return JsonResponse({'error': 'File not found'}, status=404)
            except Exception as e:
                return JsonResponse({'error': f'Error loading file: {str(e)}'}, status=500)
        
        # Quick duplicate check
        result = matcher.check_duplicate(description)
        
        # Convert numpy types
        result_clean = convert_numpy_types(result.copy())
        
        if result_clean.get('best_match'):
            result_clean['best_match'] = convert_numpy_types(result_clean['best_match'])
        
        return JsonResponse(result_clean)
        
    except json.JSONDecodeError:
        return JsonResponse({'error': 'Invalid JSON'}, status=400)
    except Exception as e:
        return JsonResponse({
            'error': f'Duplicate check failed: {str(e)}'
        }, status=500)


@require_http_methods(["GET"])
def get_file_info(request, file_id):
    """Get information about an uploaded file"""
    try:
        control_file = ControlFile.objects.get(id=file_id)
        
        # Try to get basic info
        try:
            if control_file.file.path.endswith('.csv'):
                df = pd.read_csv(control_file.file.path, nrows=0)
            else:
                # Skip first row, use row 2 as header (header=1)
                df = pd.read_excel(control_file.file.path, sheet_name=control_file.sheet_name, nrows=0, engine='openpyxl', header=1)
            
            columns = df.columns.tolist()
        except:
            columns = []
        
        return JsonResponse({
            'id': control_file.id,
            'name': control_file.name,
            'uploaded_at': control_file.uploaded_at.isoformat(),
            'sheet_name': control_file.sheet_name,
            'control_count': control_file.control_count,
            'columns': columns
        })
        
    except ControlFile.DoesNotExist:
        return JsonResponse({'error': 'File not found'}, status=404)
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=500)


@require_http_methods(["GET"])
def list_files(request):
    """List all uploaded files"""
    files = ControlFile.objects.all()
    
    return JsonResponse({
        'files': [
            {
                'id': f.id,
                'name': f.name,
                'uploaded_at': f.uploaded_at.isoformat(),
                'sheet_name': f.sheet_name,
                'control_count': f.control_count
            }
            for f in files
        ]
    })
