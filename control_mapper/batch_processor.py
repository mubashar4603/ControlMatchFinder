"""
Batch processing service for matching controls from Tab 1 against Tab 2
and outputting results to Tab 4
"""
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from typing import List, Dict, Tuple
from .services import ControlMatcher


class BatchControlMatcher:
    """Batch processor for matching controls across Excel sheets"""
    
    def __init__(self):
        self.matcher = ControlMatcher()
    
    def process_excel_file(self, file_path: str, output_path: str = None) -> str:
        """
        Process Excel file: Match Tab 1 controls against Tab 2, output to Tab 4
        
        Args:
            file_path: Path to input Excel file
            output_path: Path for output file (if None, overwrites input)
            
        Returns:
            Path to output file
        """
        if output_path is None:
            output_path = file_path
        
        # Find Tab 1 sheet name
        wb = load_workbook(file_path, read_only=True)
        available_sheets = wb.sheetnames
        wb.close()
        
        tab1_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 1 - Change Request Summary',
            'Tab 1',
            'Change Request Summary',
            'Change Request'
        ])
        
        if not tab1_sheet_name:
            raise ValueError(
                f"Could not find Tab 1 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 1 - Change Request Summary'"
            )
        
        # Load Tab 1 (Change Request Summary) - controls to match
        # Tab 1 has unstructured format, read without header
        df_tab1_raw = pd.read_excel(file_path, sheet_name=tab1_sheet_name, 
                                   header=None, engine='openpyxl')
        df_tab1_raw = df_tab1_raw.dropna(how='all')
        
        # Extract control descriptions from Tab 1
        tab1_descriptions = self._extract_tab1_descriptions(df_tab1_raw)
        
        # Find Tab 2 sheet name
        tab2_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 2 - Risk Taxonomy',
            'Tab 2',
            'Risk Taxonomy',
            'Control Inventory'
        ])
        
        if not tab2_sheet_name:
            raise ValueError(
                f"Could not find Tab 2 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 2 - Risk Taxonomy'"
            )
        
        # Load Tab 2 (Risk Taxonomy) - control inventory to match against
        df_tab2 = pd.read_excel(file_path, sheet_name=tab2_sheet_name, 
                                header=1, engine='openpyxl')  # Skip first row, row 2 is header
        df_tab2 = df_tab2.dropna(how='all')
        
        # Find Control Description column in Tab 2
        tab2_desc_col = self._find_description_column(df_tab2)
        
        if not tab2_desc_col:
            raise ValueError("Could not find 'Control Description' column in Tab 2")
        
        if not tab1_descriptions:
            raise ValueError("Could not find control descriptions in Tab 1")
        
        # Prepare Tab 2 for matching
        self.matcher.control_data = df_tab2.copy()
        self.matcher.control_data['control_description'] = df_tab2[tab2_desc_col].fillna('').astype(str)
        self.matcher.control_data['control_description_clean'] = self.matcher.control_data['control_description'].apply(
            self.matcher._clean_text
        )
        
        # Build similarity index from Tab 2
        valid_descriptions = self.matcher.control_data[
            self.matcher.control_data['control_description_clean'].str.len() > 10
        ]['control_description_clean'].tolist()
        
        if len(valid_descriptions) == 0:
            raise ValueError("No valid control descriptions found in Tab 2")
        
        self.matcher.vectorized_controls = self.matcher.vectorizer.fit_transform(valid_descriptions)
        
        # Process each control description from Tab 1
        results = []
        processed_count = 0
        skipped_count = 0
        
        for tab1_desc, tab1_context in tab1_descriptions:
            if not tab1_desc or len(tab1_desc) < 10:
                skipped_count += 1
                continue
            
            processed_count += 1
            
            # Find top 5 matches
            matches = self.matcher.find_best_match(tab1_desc, top_n=5)
            
            if not matches:
                skipped_count += 1
                continue
            
            # For each match, create a result row
            for match_idx, match in enumerate(matches[:5]):  # Top 5 matches
                result_row = {
                    'Input_Control_Description': tab1_desc,
                    'Match_Rank': match_idx + 1,
                    'Similarity_Score': f"{match['similarity_score']:.4f}",
                    'Match_Percentage': match['match_percentage'],
                }
                
                # Add Tab 1 context if available
                if tab1_context:
                    for key, val in tab1_context.items():
                        if pd.notna(val) and str(val).strip():
                            result_row[f'Input_{key}'] = str(val).strip()
                
                # Add all Tab 2 match columns
                matched_row = self._get_matched_row(df_tab2, match, tab2_desc_col)
                if matched_row is not None:
                    for col, val in matched_row.items():
                        if pd.notna(val):
                            result_row[f'Match_{col}'] = val
                
                results.append(result_row)
        
        # Create output DataFrame
        if not results:
            error_msg = (
                f"No matches found. "
                f"Found {len(tab1_descriptions)} descriptions in Tab 1, "
                f"processed {processed_count}, skipped {skipped_count}. "
                f"Found {len(valid_descriptions)} valid descriptions in Tab 2. "
                f"Please check that Tab 1 contains control descriptions and Tab 2 contains matching controls."
            )
            raise ValueError(error_msg)
        
        df_output = pd.DataFrame(results)
        
        # Load workbook to write to Tab 4
        wb = load_workbook(file_path)
        
        # Remove existing Tab 4 if it exists
        if 'Tab 4 - Control Inventory' in wb.sheetnames:
            wb.remove(wb['Tab 4 - Control Inventory'])
        
        ws = wb.create_sheet('Tab 4 - Control Inventory')
        
        # Write header row (row 1 is empty, row 2 is header)
        # Write empty first row
        ws.append([])
        
        # Write headers
        headers = df_output.columns.tolist()
        ws.append(headers)
        
        # Style header row
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        border = Border(
            left=Side(style='thin'),
            right=Side(style='thin'),
            top=Side(style='thin'),
            bottom=Side(style='thin')
        )
        
        for col_idx, header in enumerate(headers, start=1):
            cell = ws.cell(row=2, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            cell.border = border
        
        # Write data rows
        for row_idx, (_, row_data) in enumerate(df_output.iterrows()):
            row_values = []
            for col in headers:
                val = row_data.get(col, '')
                # Convert NaN to empty string
                if pd.isna(val):
                    val = ''
                row_values.append(val)
            ws.append(row_values)
            
            # Style data rows
            for col_idx in range(1, len(headers) + 1):
                cell = ws.cell(row=row_idx + 3, column=col_idx)
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        
        # Auto-adjust column widths
        for col_idx, header in enumerate(headers, start=1):
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            max_length = len(str(header))
            for row_num in range(3, ws.max_row + 1):
                cell = ws.cell(row=row_num, column=col_idx)
                if cell.value:
                    try:
                        cell_length = len(str(cell.value))
                        if cell_length > max_length:
                            max_length = cell_length
                    except:
                        pass
            adjusted_width = min(max_length + 2, 50)
            ws.column_dimensions[col_letter].width = adjusted_width
        
        # Save workbook
        wb.save(output_path)
        
        return output_path
    
    def _find_sheet_name(self, available_sheets: list, preferred_names: list) -> str:
        """Find the best matching sheet name from available sheets"""
        # Exact match first
        for preferred in preferred_names:
            if preferred in available_sheets:
                return preferred
        
        # Case-insensitive match
        available_lower = [s.lower() for s in available_sheets]
        for preferred in preferred_names:
            preferred_lower = preferred.lower()
            if preferred_lower in available_lower:
                idx = available_lower.index(preferred_lower)
                return available_sheets[idx]
        
        # Partial match
        for preferred in preferred_names:
            for available in available_sheets:
                if preferred.lower() in available.lower() or available.lower() in preferred.lower():
                    return available
        
        return None
    
    def _find_description_column(self, df: pd.DataFrame) -> str:
        """Find the Control Description column (Column L)"""
        # Try to find "Control Description" column
        for col in df.columns:
            col_str = str(col).strip().lower()
            if 'control description' in col_str or 'description' in col_str:
                return col
        # If not found by name, try column index (L is index 11, 0-based)
        if len(df.columns) > 11:
            return df.columns[11]  # Column L (0-indexed: 11)
        # Try other common columns
        for idx in [10, 9, 12, 8]:  # K, J, M, I
            if len(df.columns) > idx:
                return df.columns[idx]
        return None
    
    def _extract_tab1_descriptions(self, df: pd.DataFrame) -> List[Tuple[str, Dict]]:
        """
        Extract control descriptions from Tab 1
        Tab 1 structure: Try multiple columns to find descriptions
        Returns list of (description, context_dict) tuples
        """
        descriptions = []
        
        # Try to find description column by looking for headers first
        desc_col_idx = None
        header_row_idx = None
        
        # Look for header row (first non-empty row)
        for idx in range(min(10, len(df))):  # Check first 10 rows
            row = df.iloc[idx]
            row_values = [str(v).strip().lower() if pd.notna(v) else '' for v in row.values]
            
            # Look for "description" or "control description" in any column
            for col_idx, val in enumerate(row_values):
                if 'description' in val or 'control description' in val:
                    desc_col_idx = col_idx
                    header_row_idx = idx
                    break
            
            if desc_col_idx is not None:
                break
        
        # If no header found, try common column indices (E=4, D=3, F=5)
        if desc_col_idx is None:
            # Check column E (index 4) first
            for col_idx in [4, 3, 5, 6, 2]:
                if col_idx < len(df.columns):
                    # Sample a few rows to see if this column has descriptive text
                    sample_texts = []
                    for idx in range(min(20, len(df))):
                        val = df.iloc[idx, col_idx]
                        if pd.notna(val):
                            val_str = str(val).strip()
                            if len(val_str) > 30:  # Likely a description
                                sample_texts.append(val_str)
                    
                    # If we found several long texts, this is likely the description column
                    if len(sample_texts) >= 2:
                        desc_col_idx = col_idx
                        header_row_idx = 0  # Assume first row or no header
                        break
        
        if desc_col_idx is None:
            # Last resort: try all columns and find one with longest average text
            best_col = None
            best_avg_length = 0
            
            for col_idx in range(len(df.columns)):
                lengths = []
                for idx in range(min(50, len(df))):
                    val = df.iloc[idx, col_idx]
                    if pd.notna(val):
                        lengths.append(len(str(val).strip()))
                
                if lengths:
                    avg_length = sum(lengths) / len(lengths)
                    if avg_length > best_avg_length and avg_length > 30:
                        best_avg_length = avg_length
                        best_col = col_idx
            
            if best_col is not None:
                desc_col_idx = best_col
                header_row_idx = 0
        
        if desc_col_idx is None:
            return []  # Could not determine description column
        
        # Extract descriptions starting after header row
        start_idx = header_row_idx + 1 if header_row_idx is not None else 0
        
        for idx in range(start_idx, len(df)):
            row = df.iloc[idx]
            
            if desc_col_idx >= len(row.values):
                continue
                
            desc_val = row.values[desc_col_idx]
            if pd.notna(desc_val):
                desc_str = str(desc_val).strip()
                
                # Skip if it's clearly a header or very short
                # Reduced minimum length from 20 to 10 to catch more descriptions
                if len(desc_str) < 10:
                    continue
                    
                # Skip common header text
                desc_lower = desc_str.lower()
                skip_keywords = ['description', 'control description', 'change id', 'change title', 
                                'product', 'impacted processes', 'change request', 'tab 1']
                if any(keyword in desc_lower and len(desc_str) < 50 for keyword in skip_keywords):
                    continue
                
                # Get context from the row (Change ID, Change Title, etc.)
                context = {}
                
                # Try to find Change ID in column B (index 1) or A (index 0)
                for ctx_col_idx in [1, 0, 2]:
                    if ctx_col_idx < len(row.values):
                        ctx_val = row.values[ctx_col_idx]
                        if pd.notna(ctx_val):
                            ctx_str = str(ctx_val).strip()
                            if ctx_str and len(ctx_str) < 50:  # IDs are usually short
                                if 'Change_ID' not in context and ctx_str.lower() not in ['change id', 'change title']:
                                    context['Change_ID'] = ctx_str
                                    break
                
                # Try to find Change Title in nearby cells
                for offset in [-1, 0, 1]:
                    check_idx = idx + offset
                    if 0 <= check_idx < len(df):
                        check_row = df.iloc[check_idx]
                        for ctx_col_idx in [1, 0, 2, 3]:
                            if ctx_col_idx < len(check_row.values):
                                ctx_val = check_row.values[ctx_col_idx]
                                if pd.notna(ctx_val):
                                    ctx_str = str(ctx_val).strip()
                                    if ctx_str and 10 < len(ctx_str) < 100:
                                        skip_words = ['change id', 'change title', 'product', 'description', 
                                                     'impacted processes', 'tab 1', 'change request']
                                        if not any(skip in ctx_str.lower() for skip in skip_words):
                                            if 'Change_Title' not in context:
                                                context['Change_Title'] = ctx_str
                                                break
                
                descriptions.append((desc_str, context))
        
        return descriptions
    
    def _get_matched_row(self, df_tab2: pd.DataFrame, match: Dict, desc_col: str) -> pd.Series:
        """Get the matched row from Tab 2 based on match info"""
        # Try to find by control_id first
        control_id = match.get('control_id', '')
        description = match.get('description', '')
        
        if control_id:
            for col in df_tab2.columns:
                if 'control id' in str(col).lower():
                    try:
                        matching_rows = df_tab2[df_tab2[col].astype(str).str.strip() == str(control_id).strip()]
                        if not matching_rows.empty:
                            return matching_rows.iloc[0]
                    except:
                        pass
        
        # Fall back to description match
        if description and desc_col:
            try:
                matching_rows = df_tab2[df_tab2[desc_col].astype(str).str.strip() == str(description).strip()]
                if not matching_rows.empty:
                    return matching_rows.iloc[0]
            except:
                pass
        
        return None
