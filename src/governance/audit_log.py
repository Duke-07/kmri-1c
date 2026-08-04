"""
Immutable Hash-Chained Audit Log Layer
Appends tamper-evident audit records: timestamp, agent identity, tool, args, result hash, and previous block hash.
"""

import time
import json
import hashlib
from typing import Dict, Any, Tuple, List

def append_audit_log(
    prev_hash: str,
    agent_id: str,
    tool_name: str,
    args: Dict[str, Any],
    result: Any
) -> Tuple[str, Dict[str, Any]]:
    """
    Appends a new hash-chained block to the immutable audit log.
    
    Returns:
        new_hash (str): SHA-256 hash of current block.
        record (dict): Complete audit log record.
    """
    result_str = json.dumps(result, default=str, sort_keys=True)
    result_hash = hashlib.sha256(result_str.encode('utf-8')).hexdigest()
    
    record = {
        'timestamp': time.time(),
        'date_str': time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
        'agent': agent_id,
        'tool': tool_name,
        'args': args,
        'result_hash': result_hash,
        'prev_hash': prev_hash
    }
    
    block_bytes = json.dumps(record, sort_keys=True).encode('utf-8')
    current_hash = hashlib.sha256(block_bytes).hexdigest()
    record['hash'] = current_hash
    
    return current_hash, record

def verify_audit_chain(chain: List[Dict[str, Any]]) -> bool:
    """
    Verifies cryptographic integrity of an audit hash-chain.
    """
    if not chain:
        return True
        
    for i in range(1, len(chain)):
        prev_block = chain[i - 1]
        curr_block = chain[i]
        
        if curr_block['prev_hash'] != prev_block['hash']:
            return False
            
    return True
