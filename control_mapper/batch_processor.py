"""
Batch processing service for matching controls from Tab 4 against Tab 2
and outputting results to "Controls Matched":
1. Read control descriptions from Tab 4, Column F (Control Inventory)
2. Match against Tab 2, column L (Control Description in Risk Taxonomy)
3. Output top 3 matches to "Controls Matched" sheet with:
   - All data points from Tab 2 (Control ID, Control Name, etc.)
   - Similarity scores
   - Explanation of why each match was selected (using NLP)
"""
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from typing import List, Dict, Tuple, Optional
from .services import ControlMatcher


class BatchControlMatcher:
    """Batch processor for matching controls across Excel sheets"""
    
    def __init__(self):
        self.matcher = ControlMatcher()
    
    def process_excel_file(self, file_path: str, output_path: str = None):
        """
        Process Excel file:
        1. Read control descriptions from Tab 4, Column F (Control Inventory)
        2. Match against Tab 2, column L (Control Description in Risk Taxonomy)
        3. Output top 3 matches to "Controls Matched" sheet with:
           - All data points from matched controls (Tab 2)
           - Similarity scores
           - Explanation of why each match was selected
        
        Args:
            file_path: Path to input Excel file
            output_path: Path for output file (if None, overwrites input)
            
        Returns:
            Dictionary with:
            - 'output_path': Path to output file
            - 'new_controls_count': Number of controls with no matches
            - 'new_controls': List of control descriptions with no matches
        """
        if output_path is None:
            output_path = file_path
        
        # Load workbook
        wb = load_workbook(file_path)
        available_sheets = wb.sheetnames
        
        # Find Tab 4 sheet name (Control Inventory - contains control descriptions in Column F)
        tab4_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 4 - Control Inventory',
            'Tab 4',
            'Control Inventory',
            'Tab 4- Control Inventory'
        ])
        
        if not tab4_sheet_name:
            raise ValueError(
                f"Could not find Tab 4 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 4 - Control Inventory'"
            )
        
        # Find Tab 2 sheet name (Risk Taxonomy - contains existing controls in column L)
        tab2_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 2 - Risk Taxonomy',
            'Tab 2',
            'Risk Taxonomy'
        ])
        
        if not tab2_sheet_name:
            raise ValueError(
                f"Could not find Tab 2 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 2 - Risk Taxonomy'"
            )
        
        # Create or find "Controls Matched" sheet for output
        controls_matched_sheet_name = 'Controls Matched'
        if controls_matched_sheet_name in wb.sheetnames:
            ws_output = wb[controls_matched_sheet_name]
            # Clear existing content (keep first row empty)
            ws_output.delete_rows(2, ws_output.max_row)
        else:
            ws_output = wb.create_sheet(controls_matched_sheet_name)
        
        # Load Tab 4 - contains control descriptions in Column F
        df_tab4 = pd.read_excel(file_path, sheet_name=tab4_sheet_name, 
                                header=1, engine='openpyxl')  # Skip first row, row 2 is header
        df_tab4 = df_tab4.dropna(how='all')
        
        # Load Tab 2 - contains existing control inventory with Control Descriptions in column L
        df_tab2 = pd.read_excel(file_path, sheet_name=tab2_sheet_name, 
                                header=1, engine='openpyxl')  # Skip first row, row 2 is header
        df_tab2 = df_tab2.dropna(how='all')
        
        # Find Control Description column in Tab 2 (should be column L)
        tab2_desc_col = self._find_description_column(df_tab2)
        
        if not tab2_desc_col:
            raise ValueError("Could not find 'Control Description' column in Tab 2 (column L)")
        
        # Extract control descriptions from Tab 4, Column F
        tab4_descriptions = self._extract_tab4_descriptions(df_tab4)
        
        if not tab4_descriptions:
            raise ValueError("Could not find control descriptions in Tab 4, Column F")
        
        # Prepare Tab 2 for matching
        self.matcher.control_data = df_tab2.copy()
        self.matcher.control_data['control_description'] = df_tab2[tab2_desc_col].fillna('').astype(str)
        self.matcher.control_data['control_description_clean'] = self.matcher.control_data['control_description'].apply(
            self.matcher._clean_text
        )
        
        # Extract structured attributes for enhanced matching
        self.matcher.control_data['extracted_attributes'] = self.matcher.control_data['control_description'].apply(
            self.matcher._extract_attributes
        )
        
        # Build similarity index from Tab 2
        valid_descriptions = self.matcher.control_data[
            self.matcher.control_data['control_description_clean'].str.len() > 10
        ]['control_description_clean'].tolist()
        
        if len(valid_descriptions) == 0:
            raise ValueError("No valid control descriptions found in Tab 2 (column L)")
        
        # Use base_vectorizer for enhanced matching
        self.matcher.vectorized_controls = self.matcher.base_vectorizer.fit_transform(valid_descriptions)
        
        # Process each control description from Tab 4, Column F
        all_results = []
        processed_count = 0
        skipped_count = 0
        new_controls = []  # Track controls with no matches
        
        for tab4_desc, tab4_context in tab4_descriptions:
            if not tab4_desc or len(tab4_desc.strip()) < 10:
                skipped_count += 1
                continue
            
            processed_count += 1
            
            # Find top 3 matches (intelligent matching - returns matches down to 20-30% similarity)
            matches = self.matcher.find_best_match(tab4_desc, top_n=3)
            
            # If no matches found, mark as new control
            if not matches:
                # Create a result row indicating this is a new control
                result_row = {
                    'Input_Change_Description': tab4_desc,
                    'Match_Rank': 'NEW',
                    'Similarity_Score': 0.0,
                    'Similarity_Percentage': '0%',
                    'Match_Explanation': 'This is a new control - no matches found in existing control inventory.',
                }
                
                # Add Tab 4 context if available
                if tab4_context:
                    for key, val in tab4_context.items():
                        if pd.notna(val) and str(val).strip():
                            result_row[f'Input_{key}'] = str(val).strip()
                
                # Add empty match columns to maintain structure
                for col in df_tab2.columns:
                    result_row[f'Match_{col}'] = 'N/A - New Control'
                
                all_results.append(result_row)
                new_controls.append(tab4_desc)
                continue
            
            # Process each of the top 3 matches
            for match_rank, match in enumerate(matches[:3], start=1):
                matched_row = self._get_matched_row(df_tab2, match, tab2_desc_col)
                
                if matched_row is None:
                    continue
                
                # Generate explanation for why this match was selected
                # Use enhanced match explanation if available, otherwise generate one
                explanation = match.get('match_explanation', '')
                if not explanation:
                    explanation = self._generate_match_explanation(tab4_desc, match, matched_row[tab2_desc_col])
                
                # Build result row with all Tab 2 data points
                result_row = {
                    'Input_Change_Description': tab4_desc,
                    'Match_Rank': match_rank,
                    'Similarity_Score': match['similarity_score'],
                    'Similarity_Percentage': match['match_percentage'],
                    'Match_Explanation': explanation,
                }
                
                # Add enhanced matching details if available
                if 'dimension_scores' in match:
                    dim_scores = match['dimension_scores']
                    result_row['System_Match_Score'] = f"{dim_scores.get('system', {}).get('score', 0):.2f}"
                    result_row['Activity_Match_Score'] = f"{dim_scores.get('activity', {}).get('score', 0):.2f}"
                    result_row['Frequency_Match_Score'] = f"{dim_scores.get('frequency', {}).get('score', 0):.2f}"
                    result_row['Trigger_Response_Score'] = f"{dim_scores.get('trigger_response', {}).get('score', 0):.2f}"
                    result_row['Evidence_Match_Score'] = f"{dim_scores.get('evidence', {}).get('score', 0):.2f}"
                    result_row['Weighted_Score'] = f"{match.get('weighted_score', 0):.2f}"
                    
                    # Add dimension explanations
                    if 'system' in dim_scores:
                        result_row['System_Match_Explanation'] = dim_scores['system'].get('explanation', '')
                    if 'activity' in dim_scores:
                        result_row['Activity_Match_Explanation'] = dim_scores['activity'].get('explanation', '')
                    if 'frequency' in dim_scores:
                        result_row['Frequency_Match_Explanation'] = dim_scores['frequency'].get('explanation', '')
                
                # Add Tab 4 context if available
                if tab4_context:
                    for key, val in tab4_context.items():
                        if pd.notna(val) and str(val).strip():
                            result_row[f'Input_{key}'] = str(val).strip()
                
                # Add all Tab 2 data points
                for col in df_tab2.columns:
                    val = matched_row[col]
                    if pd.notna(val):
                        result_row[f'Match_{col}'] = val
                
                all_results.append(result_row)
        
        # Create DataFrame from results
        if not all_results:
            error_msg = (
                f"No matches found. "
                f"Found {len(tab4_descriptions)} control descriptions in Tab 4, Column F, "
                f"processed {processed_count}, skipped {skipped_count}. "
                f"Found {len(valid_descriptions)} valid descriptions in Tab 2. "
                f"Please check that Tab 4 contains control descriptions in Column F and Tab 2 contains matching controls."
            )
            raise ValueError(error_msg)
        
        df_output = pd.DataFrame(all_results)
        
        # Write to "Controls Matched" sheet
        self._write_results_to_tab4(ws_output, df_output)
        
        # Save workbook
        wb.save(output_path)
        wb.close()
        
        # Return output path and new controls info
        result_info = {
            'output_path': output_path,
            'new_controls_count': len(new_controls),
            'new_controls': new_controls
        }
        
        return result_info
    
    def process_new_flow(self, file_path: str, output_path: str = None, auto_populate: bool = True):
        """
        NEW FLOW: Process control from Tab 4, cell F7 following Non-Financial Risk and Control Change Management requirements:
        
        1. Identify the best Control Description fit:
           a) Read control description from Tab 4, cell F7
           b) Run NLP regression against all control descriptions in Tab 2, column L
           c) Score the regressions to identify which control descriptions most closely resemble the new control
           d) Display up to 10 best fit control descriptions, control names, and control IDs on Tab 4 (rows below F7)
        
        2. If auto_populate=True: Auto-populate Tab 4 (row 7) and Tab 3 (row 7) with highest scoring match.
           If auto_populate=False: Only write top 10 to Tab 4; user must accept a match to populate Tab 3/Tab 4 row 7.
        
        Args:
            file_path: Path to input Excel file
            output_path: Path for output file (if None, overwrites input)
            auto_populate: If True, populate Tab 4 row 7 and Tab 3 row 7 with best match. If False, only write top 10 to Tab 4.
            
        Returns:
            Dictionary with:
            - 'output_path': Path to output file
            - 'matches_count': Number of matches found and displayed
            - 'best_match_score': Similarity score of best match
            - 'tab4_populated': Number of fields auto-populated in Tab 4 (0 if auto_populate=False)
            - 'tab3_populated': Number of fields auto-populated in Tab 3 (0 if auto_populate=False)
            - 'matches_list': List of dicts with control_id, control_name, description, similarity_score for each match (for Accept flow)
        """
        if output_path is None:
            output_path = file_path
        
        # Load workbook
        wb = load_workbook(file_path)
        available_sheets = wb.sheetnames
        
        # Find Tab 4 sheet name
        tab4_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 4 - Control Inventory',
            'Tab 4',
            'Control Inventory',
            'Tab 4- Control Inventory'
        ])
        
        if not tab4_sheet_name:
            raise ValueError(
                f"Could not find Tab 4 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 4 - Control Inventory'"
            )
        
        # Find Tab 2 sheet name
        tab2_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 2 - Risk Taxonomy',
            'Tab 2',
            'Risk Taxonomy'
        ])
        
        if not tab2_sheet_name:
            raise ValueError(
                f"Could not find Tab 2 sheet. Available sheets: {', '.join(available_sheets)}. "
                f"Looking for: 'Tab 2 - Risk Taxonomy'"
            )
        
        # Find or create Tab 3 sheet
        tab3_sheet_name = self._find_sheet_name(available_sheets, [
            'Tab 3',
            'Tab 3 - Risk Taxonomy',
            'Risk Taxonomy Tab 3'
        ])
        
        if not tab3_sheet_name:
            # Create Tab 3 if it doesn't exist
            ws_tab3 = wb.create_sheet('Tab 3')
        else:
            ws_tab3 = wb[tab3_sheet_name]
        
        # Get Tab 4 worksheet
        ws_tab4 = wb[tab4_sheet_name]
        
        # Step 1a: Read control description from Tab 4, cell F7
        try:
            cell_f7 = ws_tab4['F7']
            control_description = str(cell_f7.value).strip() if cell_f7.value else ''
        except Exception as e:
            raise ValueError(f"Could not read control description from Tab 4, cell F7: {str(e)}")
        
        if not control_description or len(control_description) < 10:
            raise ValueError(
                "Control description in Tab 4, cell F7 is empty or too short "
                "(minimum 10 characters required)"
            )
        
        # Load Tab 2 - contains existing control inventory with Control Descriptions in column L
        df_tab2 = pd.read_excel(file_path, sheet_name=tab2_sheet_name, 
                                header=1, engine='openpyxl')  # Skip first row, row 2 is header
        df_tab2 = df_tab2.dropna(how='all')
        
        # Find Control Description column in Tab 2 (should be column L)
        tab2_desc_col = self._find_description_column(df_tab2)
        
        if not tab2_desc_col:
            raise ValueError("Could not find 'Control Description' column in Tab 2 (column L)")
        
        # Step 1b: Prepare Tab 2 for matching (using existing matching logic - DO NOT TOUCH)
        self.matcher.control_data = df_tab2.copy()
        self.matcher.control_data['control_description'] = df_tab2[tab2_desc_col].fillna('').astype(str)
        self.matcher.control_data['control_description_clean'] = self.matcher.control_data['control_description'].apply(
            self.matcher._clean_text
        )
        
        # Extract structured attributes for enhanced matching
        self.matcher.control_data['extracted_attributes'] = self.matcher.control_data['control_description'].apply(
            self.matcher._extract_attributes
        )
        
        # Build similarity index from Tab 2 (all 1000+ controls)
        valid_descriptions = self.matcher.control_data[
            self.matcher.control_data['control_description_clean'].str.len() > 10
        ]['control_description_clean'].tolist()
        
        if len(valid_descriptions) == 0:
            raise ValueError("No valid control descriptions found in Tab 2 (column L)")
        
        # Use base_vectorizer for enhanced matching (existing matching logic)
        self.matcher.vectorized_controls = self.matcher.base_vectorizer.fit_transform(valid_descriptions)
        
        # Step 1c: Run NLP regression and score to find best matches
        # Find top 10 matches using existing matching logic (searches all 1000+ controls)
        matches = self.matcher.find_best_match(control_description, top_n=10)
        
        if not matches:
            raise ValueError("No matches found for the control description in Tab 4, cell F7")
        
        # Build matches_list for API (control_id, control_name, control_owner, description, similarity_score)
        tab2_name_col = None
        tab2_id_col = None
        for col in df_tab2.columns:
            col_lower = str(col).lower()
            if 'control name' in col_lower or ('name' in col_lower and 'control' in col_lower):
                tab2_name_col = col
            elif 'control id' in col_lower or 'control_id' in col_lower:
                tab2_id_col = col

        matches_list = []
        for match in matches[:10]:
            matched_row = self._get_matched_row(df_tab2, match, tab2_desc_col)
            if matched_row is None:
                continue
            # Control ID: try exact column first, then any column containing "control" and "id" (not "description")
            cid = ''
            if tab2_id_col and tab2_id_col in matched_row.index and pd.notna(matched_row[tab2_id_col]):
                cid = self._normalize_control_id(matched_row[tab2_id_col])
            if not cid:
                cid = self._get_value_from_row_by_patterns(
                    matched_row,
                    include_any=[],
                    exclude_any=['description'],
                    include_all=['control', 'id'],
                    normalize_id=True,
                )
            cname = ''
            if tab2_name_col and tab2_name_col in matched_row.index and pd.notna(matched_row[tab2_name_col]):
                cname = str(matched_row[tab2_name_col]).strip()
            # Control Owner: try any column containing "owner" or "assigned"
            control_owner = self._get_value_from_row_by_patterns(
                matched_row, include_any=['owner', 'assigned'], exclude_any=[]
            )
            desc = ''
            if pd.notna(matched_row[tab2_desc_col]):
                desc = str(matched_row[tab2_desc_col]).strip()
            score = float(match.get('similarity_score', 0))
            try:
                tab2_row_index = int(df_tab2.index.get_loc(matched_row.name))
            except (ValueError, KeyError, TypeError):
                tab2_row_index = None
            matches_list.append({
                'control_id': cid,
                'control_name': cname,
                'control_owner': control_owner,
                'description': desc,
                'similarity_score': score,
                'tab2_row_index': tab2_row_index,
            })
        
        tab4_populated = 0
        tab3_populated = 0
        
        if auto_populate:
            # Get the highest scoring match for auto-population
            best_match = matches[0]
            best_matched_row = self._get_matched_row(df_tab2, best_match, tab2_desc_col)
            
            if best_matched_row is not None:
                # Step 2: Auto-populate Tab 4 (row 7) with control attributes from highest scoring match
                tab4_populated = self._populate_tab4(ws_tab4, 7, best_matched_row, df_tab2)
                
                # Step 3: Auto-populate Tab 3 (row 7, below headers in row 6) with Risk Taxonomy attributes from highest scoring match
                if self.matcher.enable_logging:
                    print(f"Available columns in Tab 2: {list(df_tab2.columns)}")
                    print(f"Sample row data keys: {list(best_matched_row.index)}")
                
                tab3_populated = self._populate_tab3(ws_tab3, 7, best_matched_row, df_tab2)
        
        # Step 1d: Display up to 10 best fit matches on Tab 4 (rows below F7, starting from row 8)
        # Detect Tab 4 header row (may be 2, 5, or 6 depending on template) so data goes under the right columns
        tab4_header_row = self._detect_tab4_header_row(ws_tab4)
        tab4_headers = {}
        for col_idx in range(1, ws_tab4.max_column + 1):
            header_cell = ws_tab4.cell(row=tab4_header_row, column=col_idx)
            if header_cell.value:
                header_name = str(header_cell.value).strip()
                tab4_headers[header_name] = col_idx
        
        # Find Control Description, Control Name, Control ID, and Similarity Score columns in Tab 4
        desc_col_tab4 = None
        name_col_tab4 = None
        id_col_tab4 = None
        score_col_tab4 = None
        
        for header_name, col_idx in tab4_headers.items():
            header_lower = header_name.lower()
            if 'control description' in header_lower or ('description' in header_lower and 'control' in header_lower):
                desc_col_tab4 = col_idx
            elif 'control name' in header_lower or ('name' in header_lower and 'control' in header_lower):
                name_col_tab4 = col_idx
            elif 'control id' in header_lower or 'control_id' in header_lower:
                id_col_tab4 = col_idx
            elif 'similarity' in header_lower and 'score' in header_lower:
                score_col_tab4 = col_idx
        
        # If Control Description column not found, use column F (index 6)
        if desc_col_tab4 is None:
            desc_col_tab4 = 6  # Column F
        
        # Find Control Name and Control ID columns in Tab 2 for writing match rows
        tab2_name_col = None
        tab2_id_col = None
        for col in df_tab2.columns:
            col_lower = str(col).lower()
            if 'control name' in col_lower or ('name' in col_lower and 'control' in col_lower):
                tab2_name_col = col
            elif 'control id' in col_lower or 'control_id' in col_lower:
                tab2_id_col = col
        
        # Helper: get or create Tab 4 column index for a Tab 2 column name (match by header, or add new column)
        def get_or_create_tab4_col(tab2_col_name: str) -> int:
            name_str = str(tab2_col_name).strip()
            name_lower = name_str.lower()
            name_norm = name_lower.replace('&', 'and').replace(',', '').replace('(', '').replace(')', '').replace('-', ' ')
            for h, idx in tab4_headers.items():
                h_lower = str(h).strip().lower()
                h_norm = h_lower.replace('&', 'and').replace(',', '').replace('(', '').replace(')', '').replace('-', ' ')
                if h_lower == name_lower or h_norm == name_norm:
                    return idx
            new_idx = ws_tab4.max_column + 1
            ws_tab4.cell(row=tab4_header_row, column=new_idx).value = name_str
            tab4_headers[name_str] = new_idx
            return new_idx

        # Write matches starting from row 8 (below F7) — each match row gets ALL Tab 2 columns + Similarity Score
        start_row = 8
        matches_written = 0

        for match_idx, match in enumerate(matches[:10], start=0):
            matched_row = self._get_matched_row(df_tab2, match, tab2_desc_col)

            if matched_row is None:
                continue

            current_row = start_row + match_idx

            # Write ALL Tab 2 columns for this match so each row has full control data (Product, Operational Process, Control ID, Name, Description, Owner, etc.)
            for tab2_col in df_tab2.columns:
                col_idx = get_or_create_tab4_col(tab2_col)
                val = matched_row.get(tab2_col)
                if pd.notna(val):
                    s = str(val).strip()
                    if s and s.lower() not in ('nan', 'none', ''):
                        ws_tab4.cell(row=current_row, column=col_idx).value = s
                else:
                    ws_tab4.cell(row=current_row, column=col_idx).value = ''

            # Write Similarity Score (not from Tab 2 — we add it for match ranking)
            similarity_score = match.get('similarity_score', 0)
            similarity_percentage = f"{(similarity_score * 100):.2f}%"
            score_col = score_col_tab4 or get_or_create_tab4_col('Similarity Score')
            if score_col_tab4 is None:
                score_col_tab4 = score_col
            ws_tab4.cell(row=current_row, column=score_col).value = similarity_percentage

            matches_written += 1
        
        # Save workbook
        wb.save(output_path)
        wb.close()
        
        # Return result info
        result_info = {
            'output_path': output_path,
            'matches_count': matches_written,
            'best_match_score': float(matches[0].get('similarity_score', 0)) if matches else 0,
            'tab4_populated': tab4_populated,
            'tab3_populated': tab3_populated,
            'matches_list': matches_list,
            'input_control_description': control_description,
        }
        
        return result_info
    
    def _normalize_control_id(self, value) -> str:
        """Normalize control ID so 824420.0 (float) and 824420 (int/str) compare equal."""
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return ''
        s = str(value).strip()
        if not s:
            return ''
        try:
            f = float(s)
            if f == int(f):
                return str(int(f))
        except (ValueError, TypeError):
            pass
        return s

    def _get_value_from_row_by_patterns(
        self,
        row: pd.Series,
        include_any: List[str],
        exclude_any: Optional[List[str]] = None,
        include_all: Optional[List[str]] = None,
        normalize_id: bool = False,
    ) -> str:
        """
        Return the first non-empty value from row where the column name (lower) matches.
        - include_any: column must contain at least one of these (e.g. ['owner', 'assigned']).
        - include_all: if set, column must contain all of these (e.g. ['control', 'id'] for Control ID).
        - exclude_any: column must not contain any of these (e.g. ['description']).
        """
        exclude_any = exclude_any or []
        include_all = include_all or []
        for k in row.index:
            k_lower = str(k).lower()
            if any(p in k_lower for p in exclude_any):
                continue
            if include_all and not all(p in k_lower for p in include_all):
                continue
            if include_any and not any(p in k_lower for p in include_any):
                continue
            v = row[k]
            if pd.isna(v) or not str(v).strip():
                continue
            s = str(v).strip()
            if normalize_id:
                s = self._normalize_control_id(v) or s
            return s
        return ''

    def apply_accepted_match_to_file(
        self,
        file_path: str,
        output_path: str,
        control_id: str,
        tab2_row_index: int = None,
        selected_match: dict = None,
    ):
        """
        Populate Tab 4 row 7 and Tab 3 row 7 with the row from Tab 2 that has the given control_id.
        Also populate the 'Controls Matched' sheet with full Tab 2 columns + Similarity Score.
        Used when user clicks Accept on one of the top 10 matches.
        If tab2_row_index is provided (from matches_list), use it to get the row directly for reliability.
        selected_match: optional dict from matches_list (for similarity_score in Controls Matched).
        """
        df_tab2 = pd.read_excel(file_path, sheet_name=None, header=1, engine='openpyxl')
        tab2_sheet_name = None
        for name in ['Tab 2 - Risk Taxonomy', 'Tab 2', 'Risk Taxonomy']:
            if name in df_tab2:
                tab2_sheet_name = name
                break
        if not tab2_sheet_name:
            raise ValueError("Tab 2 not found")
        
        df_tab2 = df_tab2[tab2_sheet_name].dropna(how='all')
        tab2_desc_col = self._find_description_column(df_tab2)
        if not tab2_desc_col:
            raise ValueError("Control Description column not found in Tab 2")
        
        matched_row = None
        # 1) Prefer row index from when we built the match list (avoids column name/type issues)
        if tab2_row_index is not None and 0 <= tab2_row_index < len(df_tab2):
            try:
                matched_row = df_tab2.iloc[tab2_row_index]
            except (IndexError, KeyError):
                pass
        # 2) Fallback: find row by control_id (normalize so 824420.0 in Excel matches "824420")
        if matched_row is None:
            control_id_norm = self._normalize_control_id(control_id)
            if control_id_norm:
                for col in df_tab2.columns:
                    if 'control id' in str(col).lower() or 'control_id' in str(col).lower():
                        try:
                            for idx, row in df_tab2.iterrows():
                                if pd.notna(row[col]):
                                    row_id_norm = self._normalize_control_id(row[col])
                                    if row_id_norm and row_id_norm == control_id_norm:
                                        matched_row = row
                                        break
                        except (TypeError, KeyError):
                            continue
                    if matched_row is not None:
                        break
        if matched_row is None:
            raise ValueError(f"Control ID '{control_id}' not found in Tab 2")
        
        wb = load_workbook(file_path)
        available_sheets = wb.sheetnames
        
        tab4_sheet_name = self._find_sheet_name(available_sheets, ['Tab 4 - Control Inventory', 'Tab 4', 'Control Inventory', 'Tab 4- Control Inventory'])
        tab3_sheet_name = self._find_sheet_name(available_sheets, ['Tab 3', 'Tab 3 - Risk Taxonomy', 'Tab 3 - Risk Inventory', 'Risk Taxonomy Tab 3'])
        if not tab4_sheet_name:
            raise ValueError("Tab 4 not found")
        
        ws_tab4 = wb[tab4_sheet_name]
        if tab3_sheet_name:
            ws_tab3 = wb[tab3_sheet_name]
        else:
            ws_tab3 = wb.create_sheet('Tab 3')
        
        tab4_populated = self._populate_tab4(ws_tab4, 7, matched_row, df_tab2)
        tab3_populated = self._populate_tab3(ws_tab3, 7, matched_row, df_tab2)
        
        # Populate "Controls Matched" sheet with full Tab 2 row for the accepted match
        controls_matched_sheet_name = 'Controls Matched'
        ws_controls_matched = wb[controls_matched_sheet_name] if controls_matched_sheet_name in wb.sheetnames else wb.create_sheet(controls_matched_sheet_name)
        match_dict = {
            'control_id': control_id,
            'tab2_row_index': tab2_row_index,
            'similarity_score': (selected_match or {}).get('similarity_score'),
        }
        self._populate_controls_matched_sheet(ws_controls_matched, df_tab2, [match_dict], [0])
        
        wb.save(output_path)
        wb.close()
        
        return {'tab4_populated': tab4_populated, 'tab3_populated': tab3_populated}

    def _resolve_match_to_tab2_row(self, df_tab2: pd.DataFrame, match_dict: dict):
        """Get the Tab 2 row (Series) for a match dict. Returns None if not found."""
        control_id = match_dict.get('control_id', '')
        tab2_row_index = match_dict.get('tab2_row_index')
        if tab2_row_index is not None:
            try:
                idx = int(tab2_row_index)
                if 0 <= idx < len(df_tab2):
                    return df_tab2.iloc[idx]
            except (TypeError, ValueError, IndexError, KeyError):
                pass
        control_id_norm = self._normalize_control_id(control_id)
        if not control_id_norm:
            return None
        for col in df_tab2.columns:
            if 'control id' in str(col).lower() or 'control_id' in str(col).lower():
                try:
                    for _, row in df_tab2.iterrows():
                        if pd.notna(row[col]):
                            row_id_norm = self._normalize_control_id(row[col])
                            if row_id_norm and row_id_norm == control_id_norm:
                                return row
                except (TypeError, KeyError):
                    continue
        return None

    def _resolve_tab2_cell_value(
        self,
        matched_row: pd.Series,
        col_name: str,
        current_val,
        match_dict: Optional[dict] = None,
    ) -> Optional[object]:
        """
        Resolve cell value from Tab 2 when the exact column name is missing or empty.
        Tries Tab 2 column name variants (e.g. Control Owner, Regulation Control ID) and
        match dict (e.g. control_id from the match).
        """
        if current_val is not None and not (isinstance(current_val, str) and not current_val.strip()):
            return current_val
        col_lower = str(col_name).lower().strip()

        # Control ID: use match dict first, then any Tab 2 column containing "control" and "id" (not "description")
        if 'control' in col_lower and 'id' in col_lower and 'description' not in col_lower:
            if match_dict:
                cid = match_dict.get('control_id')
                if cid is not None and str(cid).strip():
                    return str(cid).strip()
            for k in matched_row.index:
                k_lower = str(k).lower()
                if 'control' in k_lower and 'id' in k_lower and 'description' not in k_lower:
                    v = matched_row[k]
                    if pd.notna(v) and str(v).strip():
                        return self._normalize_control_id(v) or str(v).strip()
        # Control Owner: use match dict first, then any Tab 2 column containing "owner" or "assigned"
        if 'owner' in col_lower or 'assigned' in col_lower:
            if match_dict:
                owner_val = match_dict.get('control_owner')
                if owner_val is not None and str(owner_val).strip():
                    return str(owner_val).strip()
            for k in matched_row.index:
                k_lower = str(k).lower()
                if 'owner' in k_lower or 'assigned' in k_lower:
                    v = matched_row[k]
                    if pd.notna(v) and str(v).strip():
                        return str(v).strip()
        return current_val

    def apply_accepted_matches_to_file(
        self, file_path: str, output_path: str, matches_list: list, accepted_match_indices: list
    ):
        """
        Populate Tab 4 and Tab 3 with multiple accepted matches.
        First accepted -> row 7, second -> row 8, third -> row 9, etc.
        """
        if not accepted_match_indices:
            return {'tab4_populated': 0, 'tab3_populated': 0, 'rows_populated': 0}
        df_all = pd.read_excel(file_path, sheet_name=None, header=1, engine='openpyxl')
        tab2_sheet_name = None
        for name in ['Tab 2 - Risk Taxonomy', 'Tab 2', 'Risk Taxonomy']:
            if name in df_all:
                tab2_sheet_name = name
                break
        if not tab2_sheet_name:
            raise ValueError("Tab 2 not found")
        df_tab2 = df_all[tab2_sheet_name].dropna(how='all')
        tab2_desc_col = self._find_description_column(df_tab2)
        if not tab2_desc_col:
            raise ValueError("Control Description column not found in Tab 2")
        wb = load_workbook(file_path)
        available_sheets = wb.sheetnames
        tab4_sheet_name = self._find_sheet_name(available_sheets, ['Tab 4 - Control Inventory', 'Tab 4', 'Control Inventory', 'Tab 4- Control Inventory'])
        tab3_sheet_name = self._find_sheet_name(available_sheets, ['Tab 3', 'Tab 3 - Risk Taxonomy', 'Tab 3 - Risk Inventory', 'Risk Taxonomy Tab 3'])
        if not tab4_sheet_name:
            raise ValueError("Tab 4 not found")
        ws_tab4 = wb[tab4_sheet_name]
        ws_tab3 = wb[tab3_sheet_name] if tab3_sheet_name else wb.create_sheet('Tab 3')
        tab4_total = 0
        tab3_total = 0
        for i, match_idx in enumerate(accepted_match_indices):
            if match_idx < 0 or match_idx >= len(matches_list):
                continue
            selected = matches_list[match_idx]
            matched_row = self._resolve_match_to_tab2_row(df_tab2, selected)
            if matched_row is None:
                continue
            excel_row = 7 + i
            tab4_total += self._populate_tab4(ws_tab4, excel_row, matched_row, df_tab2)
            tab3_total += self._populate_tab3(ws_tab3, excel_row, matched_row, df_tab2)
        # Populate "Controls Matched" sheet with full Tab 2 columns for all accepted matches
        controls_matched_sheet_name = 'Controls Matched'
        ws_controls_matched = wb[controls_matched_sheet_name] if controls_matched_sheet_name in wb.sheetnames else wb.create_sheet(controls_matched_sheet_name)
        self._populate_controls_matched_sheet(ws_controls_matched, df_tab2, matches_list, accepted_match_indices)

        wb.save(output_path)
        wb.close()
        return {
            'tab4_populated': tab4_total,
            'tab3_populated': tab3_total,
            'rows_populated': len(accepted_match_indices),
            'controls_matched_populated': len(accepted_match_indices),
        }
    
    def _populate_controls_matched_sheet(
        self,
        ws,
        df_tab2: pd.DataFrame,
        matches_list: list,
        accepted_match_indices: list,
    ) -> int:
        """
        Populate the 'Controls Matched' sheet with all Tab 2 columns (Control ID, Control Name, etc.)
        plus Similarity Score for each accepted match. Same column structure as Tab 2.
        Applies wrapping and column widths so descriptions and headers are fully visible (like Tab 2).
        Tab 2: Control ID is often the first column (unlabeled → pandas "Unnamed: 0"); Control Owner is "Control Owner".
        """
        # Include all columns; show first Unnamed column as "Control ID" to match Tab 2
        tab2_columns = list(df_tab2.columns)
        first_unnamed_as_control_id = True
        header_display_names = []
        for c in tab2_columns:
            cs = str(c).strip()
            if (cs.startswith('Unnamed') or cs == '0') and first_unnamed_as_control_id:
                header_display_names.append('Control ID')
                first_unnamed_as_control_id = False
            else:
                header_display_names.append(str(c))
        headers = header_display_names + ['Similarity Score']
        # Clear existing data rows (keep sheet clean when re-downloading with different accepts)
        if ws.max_row > 1:
            ws.delete_rows(2, ws.max_row - 1)

        # Style helpers for header (bold, blue background, white text, wrap)
        header_fill = PatternFill(start_color="366092", end_color="366092", fill_type="solid")
        header_font = Font(bold=True, color="FFFFFF", size=11)
        header_alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        data_alignment = Alignment(wrap_text=True, vertical="top")

        # Write header row (row 1) using display names
        for col_idx, header in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col_idx, value=str(header))
            cell.font = header_font
            cell.fill = header_fill
            cell.alignment = header_alignment

        # Identify description-like columns for wider width and row-height hint
        def _is_long_text_column(name):
            n = str(name).lower()
            return any(k in n for k in ('description', 'statement', 'objective', 'regulation', 'merged'))

        rows_written = 0
        for i, match_idx in enumerate(accepted_match_indices):
            if match_idx < 0 or match_idx >= len(matches_list):
                continue
            selected = matches_list[match_idx]
            matched_row = self._resolve_match_to_tab2_row(df_tab2, selected)
            if matched_row is None:
                continue
            excel_row = 2 + i
            max_cell_len = 0
            for col_idx, col_name in enumerate(tab2_columns, start=1):
                display_name = header_display_names[col_idx - 1] if col_idx <= len(header_display_names) else str(col_name)
                # Prefer match dict for Control ID and Control Owner so accepted values are never missing
                if display_name == 'Control ID':
                    val = selected.get('control_id')
                    if val is not None and str(val).strip():
                        val = self._normalize_control_id(val) or str(val).strip()
                    else:
                        val = matched_row.get(col_name)
                elif display_name == 'Control Owner':
                    val = selected.get('control_owner')
                    if val is None or not str(val).strip():
                        val = matched_row.get(col_name)
                    else:
                        val = str(val).strip()
                else:
                    val = matched_row.get(col_name)
                if pd.isna(val) or (isinstance(val, str) and not val.strip()):
                    val = self._resolve_tab2_cell_value(matched_row, col_name, val, match_dict=selected)
                if pd.isna(val):
                    val = ''
                elif isinstance(val, (np.integer, np.int64)):
                    val = int(val)
                elif isinstance(val, (np.floating, np.float64)):
                    val = float(val)
                cell = ws.cell(row=excel_row, column=col_idx, value=val)
                cell.alignment = data_alignment
                if isinstance(val, str) and len(val) > max_cell_len:
                    max_cell_len = len(val)
            # Similarity Score cell
            similarity_score = selected.get('similarity_score', 0)
            score_cell = ws.cell(row=excel_row, column=len(tab2_columns) + 1)
            score_cell.alignment = data_alignment
            if isinstance(similarity_score, (int, float)):
                score_cell.value = round(float(similarity_score) * 100, 2)
            else:
                score_cell.value = similarity_score
            # Row height: allow wrapped text to show (roughly 15 points per line; cap at 409)
            if max_cell_len > 200:
                ws.row_dimensions[excel_row].height = min(409, 90)
            elif max_cell_len > 80:
                ws.row_dimensions[excel_row].height = min(409, 60)
            else:
                ws.row_dimensions[excel_row].height = 20
            rows_written += 1

        # Column widths: wide for description-like columns so headers and content aren't truncated
        for col_idx, col_name in enumerate(headers, start=1):
            col_letter = get_column_letter(col_idx)
            header_len = len(str(col_name))
            if _is_long_text_column(col_name):
                ws.column_dimensions[col_letter].width = max(header_len + 2, 50)
            else:
                ws.column_dimensions[col_letter].width = max(header_len + 2, 14)
        return rows_written
    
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
    
    def _extract_tab4_descriptions(self, df_tab4: pd.DataFrame) -> List[Tuple[str, Dict]]:
        """
        Extract control descriptions from Tab 4, Column F
        Column F is index 5 (0-based: A=0, B=1, C=2, D=3, E=4, F=5)
        Returns list of (description, context_dict) tuples
        """
        descriptions = []
        
        # Column F is index 5 (0-based)
        column_f_idx = 5
        
        # Check if we have enough columns
        if len(df_tab4.columns) <= column_f_idx:
            # Try to find column F by name (in case headers are shifted)
            for col_idx, col_name in enumerate(df_tab4.columns):
                col_str = str(col_name).strip()
                # Check if this might be Column F by checking if it's the 6th column
                # or if it contains "description" and is around position F
                if col_idx == column_f_idx or (col_idx >= 4 and col_idx <= 6 and 'description' in col_str.lower()):
                    column_f_idx = col_idx
                    break
        
        # If still not found, use index 5 if available, otherwise use the last column that might contain descriptions
        if len(df_tab4.columns) <= column_f_idx:
            # Fallback: try to find a column with "description" in the name
            for col_idx, col_name in enumerate(df_tab4.columns):
                col_str = str(col_name).strip().lower()
                if 'description' in col_str or 'control description' in col_str:
                    column_f_idx = col_idx
                    break
            else:
                # Last resort: use column index 5 if available, otherwise return empty
                if len(df_tab4.columns) > 5:
                    column_f_idx = 5
                else:
                    return []  # Column F not available
        
        # Get the column name for Column F
        desc_col_name = df_tab4.columns[column_f_idx]
        
        # Extract descriptions from Column F, skipping header row (already skipped by header=1)
        for idx, row in df_tab4.iterrows():
            if desc_col_name not in row.index:
                continue
                
            desc_val = row[desc_col_name]
            if pd.notna(desc_val):
                desc_str = str(desc_val).strip()
                
                # Skip if it's clearly a header or very short
                if len(desc_str) < 10:
                    continue
                    
                # Skip common header text
                desc_lower = desc_str.lower()
                skip_keywords = ['description', 'control description', 'control id', 'control name', 
                                'product', 'operational process', 'tab 4']
                if any(keyword in desc_lower and len(desc_str) < 50 for keyword in skip_keywords):
                    continue
                
                # Get context from other columns in the same row
                context = {}
                
                # Try to extract Control ID (typically in earlier columns)
                for col_name in df_tab4.columns[:column_f_idx]:
                    if col_name != desc_col_name and col_name in row.index:
                        ctx_val = row[col_name]
                        if pd.notna(ctx_val):
                            ctx_str = str(ctx_val).strip()
                            # Control IDs are usually short
                            if ctx_str and len(ctx_str) < 50 and ctx_str.lower() not in ['control id', 'control name']:
                                if 'Control_ID' not in context:
                                    context['Control_ID'] = ctx_str
                                    break
                
                # Try to extract Control Name
                for col_name in df_tab4.columns[:column_f_idx]:
                    if col_name != desc_col_name and col_name in row.index:
                        ctx_val = row[col_name]
                        if pd.notna(ctx_val):
                            ctx_str = str(ctx_val).strip()
                            if ctx_str and 5 < len(ctx_str) < 100:
                                skip_words = ['control id', 'control name', 'product', 'description', 
                                             'operational process', 'tab 4']
                                if not any(skip in ctx_str.lower() for skip in skip_words):
                                    if 'Control_Name' not in context:
                                        context['Control_Name'] = ctx_str
                                        break
                
                descriptions.append((desc_str, context))
        
        return descriptions
    
    def _extract_tab4_controls(self, df_tab4: pd.DataFrame, desc_col: Optional[str], ws_tab4, sheet_obj) -> List[Dict]:
        """
        Extract control descriptions from Tab 4
        First tries cell F7, then Control Description column
        Returns list of dicts with description, row_index, and excel_row
        """
        controls = []
        
        # First, try reading from cell F7 directly
        try:
            cell_f7 = ws_tab4['F7']
            if cell_f7.value and str(cell_f7.value).strip():
                desc_str = str(cell_f7.value).strip()
                if len(desc_str) >= 10:
                    controls.append({
                        'description': desc_str,
                        'row_index': 6,  # pandas index (0-based, row 7 = index 6)
                        'excel_row': 7   # Excel row number (1-based)
                    })
        except:
            pass
        
        # Also try to find all control descriptions in the Control Description column
        if desc_col and desc_col in df_tab4.columns:
            for idx, row in df_tab4.iterrows():
                if desc_col in row.index:
                    desc_val = row[desc_col]
                    if pd.notna(desc_val):
                        desc_str = str(desc_val).strip()
                        if len(desc_str) >= 10:
                            # Excel row = pandas index + 3 (row 1 empty, row 2 header, +1 for 0-index)
                            excel_row_num = idx + 3
                            # Skip if we already have this from F7
                            if excel_row_num != 7:
                                controls.append({
                                    'description': desc_str,
                                    'row_index': idx,
                                    'excel_row': excel_row_num
                                })
        
        return controls

    def _detect_tab4_header_row(self, ws_tab4) -> int:
        """
        Detect which row in Tab 4 contains the column headers (Product, Operational Process, Control ID, etc.).
        Templates may use row 2, 5, or 6. Returns the row number (1-based) with the most matching headers.
        """
        known_tokens = {
            'product', 'operational', 'process', 'control', 'id', 'name', 'description',
            'owner', 'key', 'state', 'type', 'frequency', 'automation', 'merged', 'partner', 'risk', 'sox', 'flag'
        }
        best_row, best_count = 2, 0
        for row in range(2, 7):  # try rows 2, 3, 4, 5, 6
            count = 0
            for col_idx in range(1, min(ws_tab4.max_column + 1, 30)):
                cell = ws_tab4.cell(row=row, column=col_idx)
                if cell.value:
                    val = str(cell.value).strip().lower()
                    if any(t in val for t in known_tokens) and len(val) > 2:
                        count += 1
            if count > best_count:
                best_count = count
                best_row = row
        return best_row
    
    def _populate_tab4(self, ws_tab4, excel_row: int, matched_row: pd.Series, df_tab2: pd.DataFrame) -> int:
        """
        Auto-populate Tab 4 with Control attributes from matched row
        Populates un-highlighted cells (control attributes like Product, Process, Key Control, etc.)
        Returns count of cells populated
        """
        populated_count = 0
        
        # Control attribute column mappings (Tab 4 columns -> Tab 2 columns)
        control_attr_mapping = {
            'Product': ['Product', 'product'],
            'Operational Process': ['Operational Process', 'operational_process', 'OperationalProcess'],
            'Control ID': ['Control ID', 'control_id', 'ControlID'],
            'Control Name': ['Control Name', 'control_name', 'ControlName'],
            'Control Owner': ['Control Owner', 'control_owner', 'ControlOwner'],
            'Key Control': ['Key Control', 'key_control', 'KeyControl'],
            'Control State': ['Control State', 'control_state', 'ControlState'],
            'Control Type': ['Control Type', 'control_type', 'ControlType'],
            'Frequency': ['Frequency', 'frequency'],
            'Level of Automation': ['Level of Automation', 'level_of_automation', 'LevelOfAutomation'],
            'Merged Control': ['Merged Control', 'merged_control', 'MergedControl'],
            'Partner Risk': ['Partner Risk', 'partner_risk', 'PartnerRisk'],
            'SOX Flag': ['SOX Flag', 'sox_flag', 'SOXFlag'],
        }
        
        tab4_header_row = self._detect_tab4_header_row(ws_tab4)
        tab4_headers = {}
        for col_idx in range(1, ws_tab4.max_column + 1):
            header_cell = ws_tab4.cell(row=tab4_header_row, column=col_idx)
            if header_cell.value:
                header_name = str(header_cell.value).strip()
                tab4_headers[header_name] = col_idx
        
        # Populate each mapped attribute
        for tab4_col_name, tab2_col_variations in control_attr_mapping.items():
            if tab4_col_name in tab4_headers:
                col_idx = tab4_headers[tab4_col_name]
                
                # Find the value in Tab 2 matched row
                value = None
                for tab2_col_name in tab2_col_variations:
                    if tab2_col_name in matched_row.index:
                        val = matched_row[tab2_col_name]
                        if pd.notna(val):
                            value = str(val).strip()
                            if value:  # Only use non-empty values
                                break
                
                # Write to Tab 4 (only if cell is empty or un-highlighted)
                if value:
                    target_cell = ws_tab4.cell(row=excel_row, column=col_idx)
                    # Check if cell is empty - populate it regardless (as per requirements)
                    if target_cell.value is None or str(target_cell.value).strip() == '':
                        target_cell.value = value
                        populated_count += 1
        
        return populated_count
    
    def _populate_tab3(self, ws_tab3, excel_row: int, matched_row: pd.Series, df_tab2: pd.DataFrame) -> int:
        """
        Auto-populate Tab 3 with Risk Taxonomy attributes from matched row
        Headers are already in row 6, data is populated in the specified row (typically row 7)
        Populates: Product, Operational Process, Risk ID, Risk Category, Risk Statement, 
        Inherent Risk, Residual Risk, Regulations (Federal, State)
        Returns count of cells populated
        """
        populated_count = 0
        
        # Risk Taxonomy attribute column mappings (Tab 3 columns -> Tab 2 columns)
        # Headers are already in row 6, starting from column B
        # Using exact column names from Tab 2 as shown in debug output
        risk_attr_mapping = {
            'Product': ['Product'],  # Exact match from Tab 2
            'Operational Process': ['Operational Process'],  # Exact match from Tab 2
            'Risk ID': ['Risk ID'],  # Exact match from Tab 2
            'Risk Category': ['Risk Category'],  # Exact match from Tab 2
            'Risk Statement': ['Risk Statement'],  # Exact match from Tab 2
            'Inherent Risk': ['Inherent Risk'],  # Exact match from Tab 2
            'Residual Risk': ['Residual Risk'],  # Exact match from Tab 2
            'Regulations (Federal & State)': ['Regulations (Federal & State)'],  # Both Tab 2 and Tab 3 use "&"
        }
        
        # Get all Tab 3 column headers from row 6 (headers are already there, don't create them)
        # NOTE: Headers start from column B (index 2), not column A (index 1)
        tab3_headers = {}
        header_row = 6  # Headers are in row 6
        
        # Read existing headers from row 6, starting from column B (index 2)
        # Check up to column Z (26) or max_column, whichever is larger
        max_col_to_check = max(ws_tab3.max_column, 26)
        # Start from column B (index 2) since headers don't start from column A
        for col_idx in range(2, max_col_to_check + 1):
            header_cell = ws_tab3.cell(row=header_row, column=col_idx)
            if header_cell.value:
                header_name = str(header_cell.value).strip()
                tab3_headers[header_name] = col_idx
        
        # Ensure we have enough rows in Tab 3
        while ws_tab3.max_row < excel_row:
            ws_tab3.append([])
        
        # Common words to ignore when matching
        common_words = {'the', 'a', 'an', 'and', 'or', 'of', 'in', 'on', 'at', 'to', 'for', 'federal', 'state'}
        
        # Populate each mapped attribute
        for tab3_col_name, tab2_col_variations in risk_attr_mapping.items():
            # Find the column index for this header in Tab 3
            col_idx = None
            
            # Try exact match first
            if tab3_col_name in tab3_headers:
                col_idx = tab3_headers[tab3_col_name]
            else:
                # Try case-insensitive and normalized match
                tab3_col_lower = tab3_col_name.lower().strip()
                # Normalize special characters for better matching
                tab3_col_normalized = tab3_col_lower.replace('&', 'and').replace(',', '').replace('(', '').replace(')', '').replace('-', ' ')
                
                for header_name, idx in tab3_headers.items():
                    header_lower = header_name.lower().strip()
                    header_normalized = header_lower.replace('&', 'and').replace(',', '').replace('(', '').replace(')', '').replace('-', ' ')
                    
                    # Exact match (case-insensitive)
                    if header_lower == tab3_col_lower:
                        col_idx = idx
                        break
                    
                    # Normalized match (handles & vs , differences)
                    if header_normalized == tab3_col_normalized:
                        col_idx = idx
                        break
                    
                    # For Regulations: special handling for "&" vs "," difference
                    if 'regulations' in tab3_col_lower and 'regulations' in header_lower:
                        if 'federal' in tab3_col_lower and 'federal' in header_lower:
                            if 'state' in tab3_col_lower and 'state' in header_lower:
                                col_idx = idx
                                break
                    
                    # Partial match - check if key terms match
                    key_terms_tab3 = set(tab3_col_normalized.split())
                    key_terms_header = set(header_normalized.split())
                    # Remove common words
                    key_terms_tab3_clean = key_terms_tab3 - common_words
                    key_terms_header_clean = key_terms_header - common_words
                    # If most key terms match, use this column
                    if len(key_terms_tab3_clean) > 0 and len(key_terms_tab3_clean.intersection(key_terms_header_clean)) >= len(key_terms_tab3_clean) * 0.7:
                        col_idx = idx
                        break
                
                # If still not found, skip this column (headers are already there, don't create new ones)
                if col_idx is None:
                    if self.matcher.enable_logging:
                        print(f"Tab 3: Header '{tab3_col_name}' not found in row {header_row}. Available headers: {list(tab3_headers.keys())}")
                    continue
            
            # Find the value in Tab 2 matched row
            value = None
            # Try all variations of column names in Tab 2
            for tab2_col_name in tab2_col_variations:
                # Try exact match first (handles trailing spaces)
                for col in matched_row.index:
                    col_str = str(col).strip()
                    tab2_col_str = str(tab2_col_name).strip()
                    if col_str == tab2_col_str:
                        val = matched_row[col]
                        if pd.notna(val):
                            value = str(val).strip()
                            if value and value.lower() not in ['nan', 'none', '']:  # Only use non-empty values
                                break
                if value:
                    break
                
                # Try case-insensitive match
                tab2_col_lower = str(tab2_col_name).lower().strip()
                for col in matched_row.index:
                    col_lower = str(col).lower().strip()
                    if col_lower == tab2_col_lower:
                        val = matched_row[col]
                        if pd.notna(val):
                            value = str(val).strip()
                            if value and value.lower() not in ['nan', 'none', '']:
                                break
                if value:
                    break
                
                # For Regulations: handle "&" vs "," difference
                if 'regulations' in tab2_col_lower or 'federal' in tab2_col_lower:
                    for col in matched_row.index:
                        col_lower = str(col).lower().strip()
                        if 'regulations' in col_lower and 'federal' in col_lower:
                            val = matched_row[col]
                            if pd.notna(val):
                                value = str(val).strip()
                                if value and value.lower() not in ['nan', 'none', '']:
                                    break
                if value:
                    break
            
            # Write to Tab 3 (populate values only, don't write headers)
            if value:
                target_cell = ws_tab3.cell(row=excel_row, column=col_idx)
                current_value = target_cell.value
                current_value_str = str(current_value).strip() if current_value else ''
                
                # Check if the cell contains the header name (template placeholder) or is empty
                # If it matches the header name, it's likely a template placeholder and should be overwritten
                header_in_cell = current_value_str.lower() == tab3_col_name.lower()
                is_empty = current_value is None or current_value_str == ''
                
                # Always write if empty, or if it contains the header name (template placeholder)
                if is_empty or header_in_cell:
                    target_cell.value = value
                    populated_count += 1
                    if self.matcher.enable_logging:
                        print(f"Tab 3: Populated {tab3_col_name} (col {col_idx}, row {excel_row}) with value: {value}")
                else:
                    # Only skip if it has a different actual value (not a template placeholder)
                    if self.matcher.enable_logging:
                        print(f"Tab 3: Skipped {tab3_col_name} (col {col_idx}, row {excel_row}) - cell already has value: {current_value}")
            else:
                if self.matcher.enable_logging:
                    print(f"Tab 3: No value found for {tab3_col_name} in Tab 2 columns")
        
        if self.matcher.enable_logging:
            print(f"Tab 3: Total fields populated: {populated_count}")
        
        return populated_count
    
    def _get_matched_row(self, df_tab2: pd.DataFrame, match: Dict, desc_col: str) -> Optional[pd.Series]:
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
        
        # Fall back to description match using index from match result
        # The match contains an index into the vectorized_controls array
        # We need to map from the vectorized index back to the original df_tab2 index
        similarity_score = match.get('similarity_score', 0)
        match_desc = match.get('description', '')
        
        # Find the matching row in df_tab2 by matching the description
        if match_desc:
            try:
                match_desc_clean = self.matcher._clean_text(match_desc)
                for idx, row in df_tab2.iterrows():
                    if pd.notna(row[desc_col]):
                        row_desc_clean = self.matcher._clean_text(str(row[desc_col]))
                        if row_desc_clean == match_desc_clean:
                            return row
            except:
                pass
        
        # Last resort: description match
        if description and desc_col:
            try:
                desc_clean = self.matcher._clean_text(description)
                for idx, row in df_tab2.iterrows():
                    if pd.notna(row[desc_col]):
                        row_desc_clean = self.matcher._clean_text(str(row[desc_col]))
                        if row_desc_clean == desc_clean:
                            return row
            except:
                pass
        
        return None
    
    def _generate_match_explanation(self, input_desc: str, match: Dict, matched_desc: str) -> str:
        """
        Generate NLP-based explanation for why this match was selected.
        Uses enhanced multi-dimensional matching if available, otherwise falls back to basic explanation.
        """
        try:
            # If enhanced matching data is available, use it
            if 'dimension_scores' in match:
                dim_scores = match['dimension_scores']
                explanation_parts = []
                
                # Build explanation from dimension scores
                if 'system' in dim_scores and dim_scores['system'].get('score', 0) >= 0.8:
                    explanation_parts.append(dim_scores['system'].get('explanation', 'Strong system match'))
                
                if 'activity' in dim_scores and dim_scores['activity'].get('score', 0) >= 0.8:
                    explanation_parts.append(dim_scores['activity'].get('explanation', 'Strong activity match'))
                
                if 'frequency' in dim_scores and dim_scores['frequency'].get('score', 0) >= 0.8:
                    explanation_parts.append(dim_scores['frequency'].get('explanation', 'Strong frequency match'))
                
                if 'trigger_response' in dim_scores and dim_scores['trigger_response'].get('score', 0) >= 0.7:
                    explanation_parts.append(dim_scores['trigger_response'].get('explanation', 'Strong trigger/response match'))
                
                if 'evidence' in dim_scores and dim_scores['evidence'].get('score', 0) >= 0.8:
                    explanation_parts.append(dim_scores['evidence'].get('explanation', 'Strong evidence match'))
                
                # Add overall weighted score context
                weighted_score = match.get('weighted_score', 0)
                if weighted_score >= 0.9:
                    explanation_parts.append("Excellent multi-dimensional match with high alignment across all key dimensions.")
                elif weighted_score >= 0.7:
                    explanation_parts.append("Strong multi-dimensional match with good alignment across key dimensions.")
                elif weighted_score >= 0.5:
                    explanation_parts.append("Moderate multi-dimensional match with some alignment.")
                
                if explanation_parts:
                    return " ".join(explanation_parts)
            
            # Fallback to basic explanation if enhanced data not available
            # Clean texts for comparison
            input_clean = self.matcher._clean_text(input_desc).lower()
            matched_clean = self.matcher._clean_text(matched_desc).lower()
            
            # Extract key terms from both texts
            input_words = set(input_clean.split())
            matched_words = set(matched_clean.split())
            
            # Find common significant terms (excluding stopwords)
            common_terms = input_words.intersection(matched_words)
            
            # Filter out common stopwords
            stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can', 'this', 'that', 'these', 'those', 'i', 'you', 'he', 'she', 'it', 'we', 'they', 'what', 'which', 'who', 'where', 'when', 'why', 'how'}
            significant_terms = [term for term in common_terms if term not in stopwords and len(term) > 3]
            
            # Build explanation
            explanation_parts = []
            
            # Add similarity score context
            similarity_score = match.get('similarity_score', 0)
            if similarity_score >= 0.8:
                explanation_parts.append("Very high semantic similarity")
            elif similarity_score >= 0.6:
                explanation_parts.append("High semantic similarity")
            elif similarity_score >= 0.4:
                explanation_parts.append("Moderate semantic similarity")
            else:
                explanation_parts.append("Partial semantic similarity")
            
            # Add key matching terms
            if significant_terms:
                # Limit to top 5 most relevant terms
                significant_terms = sorted(significant_terms, key=lambda x: len(x), reverse=True)[:5]
                terms_str = ", ".join(significant_terms[:3])  # Show top 3
                explanation_parts.append(f"Shared key terms: {terms_str}")
            
            # Add domain/context similarity
            # Look for domain-specific terms
            domain_keywords = {
                'control': ['control', 'monitor', 'verify', 'review', 'check', 'validate'],
                'risk': ['risk', 'threat', 'vulnerability', 'exposure'],
                'process': ['process', 'procedure', 'workflow', 'operation'],
                'data': ['data', 'information', 'record', 'file', 'document'],
                'system': ['system', 'application', 'platform', 'software'],
                'compliance': ['compliance', 'regulatory', 'regulation', 'audit', 'sox'],
                'financial': ['financial', 'payment', 'transaction', 'account', 'balance'],
                'security': ['security', 'access', 'authentication', 'authorization', 'encryption']
            }
            
            input_domains = []
            matched_domains = []
            for domain, keywords in domain_keywords.items():
                if any(kw in input_clean for kw in keywords):
                    input_domains.append(domain)
                if any(kw in matched_clean for kw in keywords):
                    matched_domains.append(domain)
            
            common_domains = set(input_domains).intersection(set(matched_domains))
            if common_domains:
                domains_str = ", ".join(common_domains)
                explanation_parts.append(f"Common domain context: {domains_str}")
            
            # Combine explanation
            if explanation_parts:
                explanation = ". ".join(explanation_parts) + "."
            else:
                explanation = f"Matched based on semantic similarity score of {similarity_score:.2%}."
            
            return explanation
            
        except Exception as e:
            # Fallback explanation
            similarity_score = match.get('similarity_score', 0)
            return f"Matched based on semantic similarity analysis with a score of {similarity_score:.2%}."
    
    def _write_results_to_tab4(self, ws_output, df_results: pd.DataFrame):
        """
        Write results to "Controls Matched" sheet with proper formatting
        """
        # Write empty first row
        ws_output.append([])
        
        # Write headers (row 2)
        headers = df_results.columns.tolist()
        ws_output.append(headers)
        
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
            cell = ws_output.cell(row=2, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = header_alignment
            cell.border = border
        
        # Write data rows
        for row_idx, (_, row_data) in enumerate(df_results.iterrows(), start=3):
            row_values = []
            for col in headers:
                val = row_data.get(col, '')
                # Convert NaN to empty string
                if pd.isna(val):
                    val = ''
                else:
                    val = str(val)
                row_values.append(val)
            
            ws_output.append(row_values)
            
            # Style data rows
            for col_idx in range(1, len(headers) + 1):
                cell = ws_output.cell(row=row_idx, column=col_idx)
                cell.border = border
                cell.alignment = Alignment(vertical="top", wrap_text=True)
        
        # Auto-adjust column widths
        for col_idx, header in enumerate(headers, start=1):
            col_letter = ws_output.cell(row=1, column=col_idx).column_letter
            max_length = len(str(header))
            for row_num in range(3, ws_output.max_row + 1):
                cell = ws_output.cell(row=row_num, column=col_idx)
                if cell.value:
                    try:
                        cell_length = len(str(cell.value))
                        if cell_length > max_length:
                            max_length = cell_length
                    except:
                        pass
            adjusted_width = min(max_length + 2, 50)
            ws_output.column_dimensions[col_letter].width = adjusted_width
