"""
Utility functions for parsing and mapping control data
"""
import pandas as pd
from typing import Dict, Any, Optional, List
from openpyxl import load_workbook
import re


def get_excel_sheet_names(file_path: str) -> List[str]:
    """Get list of available sheet names from an Excel file"""
    try:
        workbook = load_workbook(file_path, read_only=True)
        return workbook.sheetnames
    except Exception:
        return []


def find_best_sheet_name(file_path: str, preferred_name: str = None) -> str:
    """
    Find the best sheet name to use, trying preferred name first,
    then common variations, then just the first sheet
    """
    sheet_names = get_excel_sheet_names(file_path)
    
    if not sheet_names:
        return preferred_name or 'Sheet1'
    
    # If preferred name is provided and exists, use it
    if preferred_name and preferred_name in sheet_names:
        return preferred_name
    
    # Try common variations
    common_names = [
        'Tab 2 - Risk Taxonomy',
        'Tab 2',
        'Risk Taxonomy',
        'Control Inventory',
        'Tab 4 - Control Inventory',
        'Sheet1',
        'Sheet 1',
    ]
    
    for name in common_names:
        if name in sheet_names:
            return name
    
    # Just use the first sheet
    return sheet_names[0]


def normalize_column_name(col_name: str) -> str:
    """Normalize column names to handle variations"""
    if not isinstance(col_name, str):
        return str(col_name)
    return col_name.strip().lower().replace('_', ' ').replace('-', ' ')


def map_excel_row_to_control_record(row: pd.Series, row_number: int) -> Dict[str, Any]:
    """
    Map an Excel row to a ControlRecord dictionary
    
    Handles various column name formats and maps them to model fields
    """
    # Create a normalized column mapping
    normalized_cols = {normalize_column_name(k): k for k in row.index}
    
    def get_value(key_variations, default=''):
        """Try multiple key variations"""
        for key in key_variations:
            norm_key = normalize_column_name(key)
            if norm_key in normalized_cols:
                value = row[normalized_cols[norm_key]]
                if pd.isna(value):
                    return default
                return str(value).strip()
        return default
    
    return {
        'product': get_value(['Product', 'product']),
        'operational_process': get_value(['Operational Process', 'operational_process', 'OperationalProcess']),
        'risk_id': get_value(['Risk ID', 'risk_id', 'RiskID']),
        'risk_category': get_value(['Risk Category', 'risk_category', 'RiskCategory']),
        'risk_statement': get_value(['Risk Statement', 'risk_statement', 'RiskStatement']),
        'inherent_risk': get_value(['Inherent Risk', 'inherent_risk', 'InherentRisk']),
        'residual_risk': get_value(['Residual Risk', 'residual_risk', 'ResidualRisk']),
        'regulations': get_value(['Regulations (Federal & State)', 'Regulations', 'regulations', 'Federal & State']),
        'control_id': get_value(['Control ID', 'control_id', 'ControlID']),
        'control_name': get_value(['Control Name', 'control_name', 'ControlName']),
        'control_description': get_value(['Control Description', 'control_description', 'ControlDescription']),
        'control_owner': get_value(['Control Owner', 'control_owner', 'ControlOwner']),
        'key_control': get_value(['Key Control', 'key_control', 'KeyControl']),
        'control_state': get_value(['Control State', 'control_state', 'ControlState']),
        'control_type': get_value(['Control Type', 'control_type', 'ControlType']),
        'frequency': get_value(['Frequency', 'frequency']),
        'level_of_automation': get_value(['Level of Automation', 'level_of_automation', 'LevelOfAutomation', 'Automation']),
        'merged_control': get_value(['Merged Control', 'merged_control', 'MergedControl']),
        'partner_risk': get_value(['Partner Risk', 'partner_risk', 'PartnerRisk']),
        'sox_flag': get_value(['SOX Flag', 'sox_flag', 'SOXFlag', 'SOX']),
        'row_number': row_number,
    }
