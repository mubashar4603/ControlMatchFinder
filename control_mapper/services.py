"""
NLP-based control matching service using TF-IDF and cosine similarity
"""
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re
from typing import List, Dict, Tuple, Optional


class ControlMatcher:
    """Service for matching control descriptions using NLP techniques"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words='english',
            ngram_range=(1, 3),  # Unigrams, bigrams, and trigrams
            min_df=1,
            max_df=0.95
        )
        self.control_data = None
        self.vectorized_controls = None
        self.control_records = None  # Store ControlRecord objects for database access
    
    def load_controls_from_file(self, file_path: str, sheet_name: str = 'Sheet1', 
                                description_column: str = 'L') -> pd.DataFrame:
        """
        Load controls from Excel/CSV file
        
        Args:
            file_path: Path to the file
            sheet_name: Name of the sheet to read (for Excel)
            description_column: Column letter containing control descriptions
            
        Returns:
            DataFrame with control data
        """
        try:
            if file_path.endswith('.csv'):
                df = pd.read_csv(file_path)
            else:
                df = pd.read_excel(file_path, sheet_name=sheet_name, engine='openpyxl')
            
            # Convert column letter to index
            col_idx = self._column_letter_to_index(description_column)
            
            # Get all columns
            columns = df.columns.tolist()
            
            # Extract control descriptions from specified column
            if col_idx < len(columns):
                desc_col = columns[col_idx]
            else:
                # Try to find a column that might contain descriptions
                desc_col = None
                for col in columns:
                    if 'description' in col.lower() or 'control' in col.lower():
                        desc_col = col
                        break
                
                if desc_col is None:
                    desc_col = columns[0] if columns else None
            
            # Clean and prepare data
            df['control_description'] = df[desc_col].fillna('').astype(str)
            df['control_description_clean'] = df['control_description'].apply(self._clean_text)
            
            # Store original data
            self.control_data = df
            
            return df
            
        except Exception as e:
            raise ValueError(f"Error loading file: {str(e)}")
    
    def _column_letter_to_index(self, column_letter: str) -> int:
        """Convert Excel column letter (A, B, ..., Z, AA, AB, ...) to 0-based index"""
        column_letter = column_letter.upper()
        result = 0
        for char in column_letter:
            result = result * 26 + (ord(char) - ord('A') + 1)
        return result - 1
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text for better matching"""
        if not isinstance(text, str):
            return ""
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Remove special characters but keep punctuation for context
        text = re.sub(r'[^\w\s.,;:!?()-]', ' ', text)
        
        return text.strip().lower()
    
    def load_controls_from_db(self, file_id: int):
        """
        Load controls from database
        
        Args:
            file_id: ControlFile ID to load controls from
        """
        from .models import ControlRecord
        
        control_records = ControlRecord.objects.filter(control_file_id=file_id).order_by('row_number')
        
        if not control_records.exists():
            raise ValueError(f"No controls found for file_id {file_id}")
        
        # Convert to DataFrame for compatibility
        data = []
        self.control_records = list(control_records)
        
        for record in control_records:
            data.append({
                'id': record.id,
                'control_id': record.control_id,
                'control_name': record.control_name,
                'control_description': record.control_description,
                'control_description_clean': self._clean_text(record.control_description),
                'product': record.product,
                'risk_category': record.risk_category,
                'control_owner': record.control_owner,
                'control_type': record.control_type,
                'frequency': record.frequency,
            })
        
        self.control_data = pd.DataFrame(data)
    
    def build_similarity_index(self):
        """Build TF-IDF vectors for all controls"""
        if self.control_data is None or len(self.control_data) == 0:
            raise ValueError("No control data loaded. Please load controls first.")
        
        # Filter out empty descriptions
        valid_mask = self.control_data['control_description_clean'].str.len() > 10
        valid_descriptions = self.control_data[valid_mask]['control_description_clean'].tolist()
        
        if len(valid_descriptions) == 0:
            raise ValueError("No valid control descriptions found.")
        
        # Vectorize all control descriptions
        self.vectorized_controls = self.vectorizer.fit_transform(valid_descriptions)
    
    def find_best_match(self, input_description: str, top_n: int = 5) -> List[Dict]:
        """
        Find best matching controls for a given description
        
        Args:
            input_description: The control description to match
            top_n: Number of top matches to return
            
        Returns:
            List of dictionaries containing match details
        """
        if self.vectorized_controls is None:
            raise ValueError("Similarity index not built. Call build_similarity_index() first.")
        
        # Clean input description
        clean_input = self._clean_text(input_description)
        
        if len(clean_input) < 10:
            return []
        
        # Vectorize input
        input_vector = self.vectorizer.transform([clean_input])
        
        # Calculate cosine similarity
        similarities = cosine_similarity(input_vector, self.vectorized_controls)[0]
        
        # Get top N matches
        top_indices = np.argsort(similarities)[::-1][:top_n]
        
        # Filter out very low similarity scores
        threshold = 0.1
        matches = []
        
        for idx in top_indices:
            similarity = float(similarities[idx])
            
            if similarity < threshold:
                continue
            
            # Get original row index
            valid_mask = self.control_data['control_description_clean'].str.len() > 10
            valid_data = self.control_data[valid_mask]
            valid_indices = valid_data.index.tolist()
            
            if idx >= len(valid_indices):
                continue
                
            data_idx = valid_indices[idx]
            row = valid_data.loc[data_idx]
            
            # Get control record ID if available (convert numpy types to Python native)
            control_record_id = row.get('id', None)
            if control_record_id is not None:
                if isinstance(control_record_id, (np.integer, np.int64)):
                    control_record_id = int(control_record_id)
            
            match_info = {
                'control_id': str(row.get('control_id', '')),
                'control_name': str(row.get('control_name', '')),
                'description': str(row.get('control_description', '')),
                'similarity_score': float(similarity),  # Ensure float, not numpy float
                'match_percentage': f"{similarity * 100:.2f}%",
                'control_record_id': control_record_id,
                'product': str(row.get('product', '')),
                'risk_category': str(row.get('risk_category', '')),
                'control_owner': str(row.get('control_owner', '')),
                'control_type': str(row.get('control_type', '')),
                'frequency': str(row.get('frequency', '')),
            }
            
            matches.append(match_info)
        
        return matches
    
    def extract_key_terms(self, description: str, top_n: int = 10) -> List[str]:
        """Extract key terms from a description using TF-IDF"""
        if self.vectorizer.vocabulary_ is None:
            return []
        
        clean_desc = self._clean_text(description)
        vector = self.vectorizer.transform([clean_desc])
        
        # Get feature names
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Get top terms
        scores = vector.toarray()[0]
        top_indices = np.argsort(scores)[::-1][:top_n]
        
        return [feature_names[i] for i in top_indices if scores[i] > 0]

