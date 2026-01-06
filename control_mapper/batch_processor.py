"""
Batch processing service for matching controls from Tab 1 against Tab 2
and outputting results to Tab 4:
1. Read change descriptions from Tab 1 (Change Request Summary)
2. Match against Tab 2, column L (Control Description)
3. Output top 3 matches to Tab 4 (Control Inventory) with:
   - All data points from Tab 2 (Control ID, Control Name, etc.)
   - Similarity scores
   - Explanation of why each match was selected (using NLP)
"""
import pandas as pd
import numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from typing import List, Dict, Tuple, Optional
from .services import ControlMatcher


class BatchControlMatcher:
    """Batch processor for matching controls across Excel sheets"""
    
    def __init__(self):
        self.matcher = ControlMatcher()
    
    def process_excel_file(self, file_path: str, output_path: str = None) -> str:
        """
        Process Excel file:
        1. Read change descriptions from Tab 1 (Change Request Summary)
        2. Match against Tab 2, column L (Control Description in Risk Taxonomy)
        3. Output top 3 matches to Tab 4 (Control Inventory) with:
           - All data points from matched controls (Tab 2)
           - Similarity scores
           - Explanation of why each match was selected
        
        Args:
            file_path: Path to input Excel file
            output_path: Path for output file (if None, overwrites input)
            
        Returns:
            Path to output file
        """
        if output_path is None:
            output_path = file_path
        
        # Load workbook
        wb = load_workbook(file_path)
        available_sheets = wb.sheetnames
        
        # Find Tab 1 sheet name (Change Request Summary - contains change descriptions)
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
        
        # Load Tab 1 - contains change descriptions
        df_tab1_raw = pd.read_excel(file_path, sheet_name=tab1_sheet_name, 
                                   header=None, engine='openpyxl')
        df_tab1_raw = df_tab1_raw.dropna(how='all')
        
        # Load Tab 2 - contains existing control inventory with Control Descriptions in column L
        df_tab2 = pd.read_excel(file_path, sheet_name=tab2_sheet_name, 
                                header=1, engine='openpyxl')  # Skip first row, row 2 is header
        df_tab2 = df_tab2.dropna(how='all')
        
        # Find Control Description column in Tab 2 (should be column L)
        tab2_desc_col = self._find_description_column(df_tab2)
        
        if not tab2_desc_col:
            raise ValueError("Could not find 'Control Description' column in Tab 2 (column L)")
        
        # Extract change descriptions from Tab 1
        tab1_descriptions = self._extract_tab1_descriptions(df_tab1_raw)
        
        if not tab1_descriptions:
            raise ValueError("Could not find change descriptions in Tab 1")
        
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
            raise ValueError("No valid control descriptions found in Tab 2 (column L)")
        
        self.matcher.vectorized_controls = self.matcher.vectorizer.fit_transform(valid_descriptions)
        
        # Process each change description from Tab 1
        all_results = []
        processed_count = 0
        skipped_count = 0
        
        for tab1_desc, tab1_context in tab1_descriptions:
            if not tab1_desc or len(tab1_desc.strip()) < 10:
                skipped_count += 1
                continue
            
            processed_count += 1
            
            # Find top 3 matches
            matches = self.matcher.find_best_match(tab1_desc, top_n=3)
            
            if not matches:
                skipped_count += 1
                continue
            
            # Process each of the top 3 matches
            for match_rank, match in enumerate(matches[:3], start=1):
                matched_row = self._get_matched_row(df_tab2, match, tab2_desc_col)
                
                if matched_row is None:
                    continue
                
                # Generate explanation for why this match was selected
                explanation = self._generate_match_explanation(tab1_desc, match, matched_row[tab2_desc_col])
                
                # Build result row with all Tab 2 data points
                result_row = {
                    'Input_Change_Description': tab1_desc,
                    'Match_Rank': match_rank,
                    'Similarity_Score': match['similarity_score'],
                    'Similarity_Percentage': match['match_percentage'],
                    'Match_Explanation': explanation,
                }
                
                # Add Tab 1 context if available
                if tab1_context:
                    for key, val in tab1_context.items():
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
                f"Found {len(tab1_descriptions)} change descriptions in Tab 1, "
                f"processed {processed_count}, skipped {skipped_count}. "
                f"Found {len(valid_descriptions)} valid descriptions in Tab 2. "
                f"Please check that Tab 1 contains change descriptions and Tab 2 contains matching controls."
            )
            raise ValueError(error_msg)
        
        df_output = pd.DataFrame(all_results)
        
        # Write to "Controls Matched" sheet
        self._write_results_to_tab4(ws_output, df_output)
        
        # Save workbook
        wb.save(output_path)
        wb.close()
        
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
        
        # Get all Tab 4 column headers (assume row 2 is header)
        tab4_headers = {}
        for col_idx in range(1, ws_tab4.max_column + 1):
            header_cell = ws_tab4.cell(row=2, column=col_idx)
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
        Populates un-highlighted cells (risk attributes like Risk ID, Risk Category, Risk Statement, etc.)
        Returns count of cells populated
        """
        populated_count = 0
        
        # Risk Taxonomy attribute column mappings (Tab 3 columns -> Tab 2 columns)
        risk_attr_mapping = {
            'Risk ID': ['Risk ID', 'risk_id', 'RiskID'],
            'Risk Category': ['Risk Category', 'risk_category', 'RiskCategory'],
            'Risk Statement': ['Risk Statement', 'risk_statement', 'RiskStatement'],
            'Inherent Risk': ['Inherent Risk', 'inherent_risk', 'InherentRisk'],
            'Residual Risk': ['Residual Risk', 'residual_risk', 'ResidualRisk'],
            'Regulations': ['Regulations (Federal & State)', 'Regulations', 'regulations', 'Federal & State'],
        }
        
        # Ensure Tab 3 has headers in row 2 (create if needed)
        if ws_tab3.max_row < 2:
            # Create header row
            headers = list(risk_attr_mapping.keys())
            for col_idx, header in enumerate(headers, start=1):
                ws_tab3.cell(row=1, column=col_idx).value = ''  # Empty row 1
                ws_tab3.cell(row=2, column=col_idx).value = header
        
        # Get all Tab 3 column headers
        tab3_headers = {}
        for col_idx in range(1, ws_tab3.max_column + 1):
            header_cell = ws_tab3.cell(row=2, column=col_idx)
            if header_cell.value:
                header_name = str(header_cell.value).strip()
                tab3_headers[header_name] = col_idx
        
        # Ensure we have enough rows in Tab 3
        while ws_tab3.max_row < excel_row:
            ws_tab3.append([])
        
        # Populate each mapped attribute
        for tab3_col_name, tab2_col_variations in risk_attr_mapping.items():
            if tab3_col_name not in tab3_headers:
                # Create column if it doesn't exist
                new_col_idx = ws_tab3.max_column + 1
                ws_tab3.cell(row=1, column=new_col_idx).value = ''  # Empty row 1
                ws_tab3.cell(row=2, column=new_col_idx).value = tab3_col_name
                tab3_headers[tab3_col_name] = new_col_idx
            
            col_idx = tab3_headers[tab3_col_name]
            
            # Find the value in Tab 2 matched row
            value = None
            for tab2_col_name in tab2_col_variations:
                if tab2_col_name in matched_row.index:
                    val = matched_row[tab2_col_name]
                    if pd.notna(val):
                        value = str(val).strip()
                        if value:  # Only use non-empty values
                            break
            
            # Write to Tab 3 (only if cell is empty)
            if value:
                target_cell = ws_tab3.cell(row=excel_row, column=col_idx)
                if target_cell.value is None or str(target_cell.value).strip() == '':
                    target_cell.value = value
                    populated_count += 1
        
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
        Generate NLP-based explanation for why this match was selected
        Uses key term extraction and semantic similarity analysis
        """
        try:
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
