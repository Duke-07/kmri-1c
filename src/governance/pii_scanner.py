"""
PII Scanner & Compliance Data Gate
Scans ingested dataframes and logs to detect any personally identifiable information (PII) before storage.
"""

import re
import pandas as pd
from typing import Dict, Any, List

PII_PATTERNS = {
    'email': re.compile(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'),
    'phone': re.compile(r'\b(?:\+91|0)?[6-9]\d{9}\b'),
    'pan': re.compile(r'[A-Z]{5}[0-9]{4}[A-Z]{1}'),
    'aadhaar': re.compile(r'\b\d{4}\s?\d{4}\s?\d{4}\b')
}

def scan_dataframe_for_pii(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Scans a pandas DataFrame for PII leaks in string columns.
    """
    found_pii = []
    
    for col in df.select_dtypes(include=['object', 'string']).columns:
        col_series = df[col].astype(str)
        for name, pattern in PII_PATTERNS.items():
            matches = col_series.apply(lambda val: bool(pattern.search(val)))
            if matches.any():
                found_pii.append({'column': col, 'pattern_type': name, 'count': int(matches.sum())})
                
    return {
        'pii_detected': len(found_pii) > 0,
        'violations': found_pii,
        'status': 'FAIL' if len(found_pii) > 0 else 'PASS'
    }
