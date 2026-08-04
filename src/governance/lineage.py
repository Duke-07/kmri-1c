"""
Data Lineage Tracker (Glue / OpenLineage standard)
Emits data lineage events tracing raw market inputs through PIT feature transformations to final scoring.
"""

import time
import json
from typing import Dict, List, Any

class DataLineageTracker:
    def __init__(self):
        self.events: List[Dict[str, Any]] = []

    def emit_lineage_event(
        self,
        job_name: str,
        inputs: List[str],
        outputs: List[str],
        transformation_summary: str
    ) -> Dict[str, Any]:
        """
        Emits an OpenLineage-compatible lineage event.
        """
        event = {
            'eventTime': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
            'job': {'name': job_name, 'namespace': 'quant-pipeline'},
            'inputs': [{'name': inp} for inp in inputs],
            'outputs': [{'name': out} for out in outputs],
            'transformation': transformation_summary
        }
        self.events.append(event)
        return event

    def get_lineage_json(self) -> str:
        return json.dumps(self.events, indent=2)
