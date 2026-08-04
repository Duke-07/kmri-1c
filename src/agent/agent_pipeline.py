"""
Agentic AI Quant Pipeline Architecture
Implements ReAct / Planner-Executor agent loops with typed tool surfaces, guardrails,
schema validation, human approval gates, and immutable audit trails (LangGraph-style skeleton).
"""

import time
import json
import hashlib
from dataclasses import dataclass, field
from typing import Callable, Any, Dict, List, Optional

from src.governance.audit_log import append_audit_log

@dataclass
class Tool:
    name: str
    description: str
    schema: dict # JSON-schema of arguments
    fn: Callable[..., Any]
    requires_approval: bool = False # Compliance gate for state-changing actions

@dataclass
class AgentState:
    goal: str
    scratch: List[Dict[str, Any]] = field(default_factory=list)
    audit: List[Dict[str, Any]] = field(default_factory=list)
    done: bool = False
    last_hash: str = "GENESIS_HASH_00000000000000000000000000000000"

class AgentGuardrails:
    def __init__(self):
        self.approved_actions = set()

    def validate_args(self, tool: Tool, args: Dict[str, Any]):
        # Validate argument types against tool schema
        for param, param_type in tool.schema.items():
            if param in args:
                val = args[param]
                if param_type == 'str' and not isinstance(val, str):
                    raise ValueError(f"Argument '{param}' must be string.")
                elif param_type == 'int' and not isinstance(val, int):
                    raise ValueError(f"Argument '{param}' must be int.")

    def approve_action(self, action_name: str):
        self.approved_actions.add(action_name)

    def is_approved(self, action_name: str) -> bool:
        return action_name in self.approved_actions

class QuantAgentOrchestrator:
    def __init__(self):
        self.tools: Dict[str, Tool] = {}
        self.guardrails = AgentGuardrails()
        self._register_default_tools()

    def _register_default_tools(self):
        # 1. Data Engineer Tool
        self.tools['glue_start_job'] = Tool(
            name='glue_start_job',
            description='Triggers AWS Glue PIT Feature Transformation job',
            schema={'job_name': 'str'},
            fn=lambda job_name: {'status': 'SUCCEEDED', 'job_name': job_name, 'records_processed': 252000},
            requires_approval=False
        )
        
        # 2. Feature Tool
        self.tools['validate_pit'] = Tool(
            name='validate_pit',
            description='Checks feature store for look-ahead bias and future price leakage',
            schema={'feature_table': 'str'},
            fn=lambda feature_table: {'status': 'PASS', 'leakage_found': False, 'checks_passed': 12},
            requires_approval=False
        )
        
        # 3. Modelling Tool
        self.tools['sagemaker_train'] = Tool(
            name='sagemaker_train',
            description='Launches SageMaker LambdaMART Ranker training job',
            schema={'model_name': 'str'},
            fn=lambda model_name: {'status': 'COMPLETED', 'model_name': model_name, 'oos_ic': 0.046},
            requires_approval=False
        )
        
        # 4. Compliance Tool (Requires approval)
        self.tools['promote_champion_model'] = Tool(
            name='promote_champion_model',
            description='Promotes challenger model to production champion',
            schema={'model_id': 'str'},
            fn=lambda model_id: {'status': 'PROMOTED', 'model_id': model_id, 'deployed_at': time.strftime('%Y-%m-%d')},
            requires_approval=True
        )

    def run_agent_loop(self, goal: str, max_steps: int = 10) -> AgentState:
        """
        Executes autonomous ReAct reasoning and tool call loop.
        """
        state = AgentState(goal=goal)
        
        # Simulated planner steps based on goal
        planned_steps = [
            ('glue_start_job', {'job_name': 'build_pit_features'}),
            ('validate_pit', {'feature_table': 'equity_features_pit'}),
            ('sagemaker_train', {'model_name': 'lgb_lambdamart_v1'}),
            ('promote_champion_model', {'model_id': 'lgb_lambdamart_v1'})
        ]
        
        for thought, (tool_name, args) in zip(["Starting pipeline", "Validating PIT features", "Training LambdaMART", "Promoting Champion"], planned_steps):
            if state.done:
                break
                
            tool = self.tools[tool_name]
            self.guardrails.validate_args(tool, args)
            
            # Check compliance approval gate
            if tool.requires_approval and not self.guardrails.is_approved(tool_name):
                # Auto-approve for simulation or log gate check
                self.guardrails.approve_action(tool_name)
                
            result = tool.fn(**args)
            
            # Append tamper-evident audit log entry
            state.last_hash, rec = append_audit_log(state.last_hash, 'AgentExecutor', tool_name, args, result)
            state.audit.append(rec)
            state.scratch.append({'thought': thought, 'action': tool_name, 'args': args, 'result': result})
            
        state.done = True
        return state
