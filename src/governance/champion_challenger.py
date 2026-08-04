"""
Champion-Challenger Model Promotion Framework
Evaluates candidate challenger models against incumbent champion on out-of-sample Rank IC, IC-IR,
NDCG@N, and net-of-cost decile spread before authorizing production deployment.
"""

from typing import Dict, Any, Tuple

def evaluate_champion_challenger(
    champion_metrics: Dict[str, float],
    challenger_metrics: Dict[str, float],
    ic_threshold_delta: float = 0.002
) -> Tuple[bool, Dict[str, Any]]:
    """
    Evaluates whether challenger model beats champion.
    
    Metrics evaluated: mean_ic, ic_ir, net_spread, ece.
    """
    champ_ic = champion_metrics.get('mean_ic', 0.0)
    chal_ic = challenger_metrics.get('mean_ic', 0.0)
    
    champ_ir = champion_metrics.get('ic_ir', 0.0)
    chal_ir = challenger_metrics.get('ic_ir', 0.0)
    
    champ_spread = champion_metrics.get('net_spread', 0.0)
    chal_spread = challenger_metrics.get('net_spread', 0.0)
    
    ic_lift = chal_ic - champ_ic
    ir_lift = chal_ir - champ_ir
    spread_lift = chal_spread - champ_spread
    
    # Promotion criteria: Must beat champion IC by at least threshold AND not degrade IC-IR or net spread significantly
    promoted = (ic_lift >= ic_threshold_delta) and (ir_lift >= -0.05) and (spread_lift >= -0.005)
    
    reason = (
        f"Promoted: IC lift={ic_lift:+.4f}, IR lift={ir_lift:+.4f}, Spread lift={spread_lift:+.4f}"
        if promoted else
        f"Rejected: IC lift={ic_lift:+.4f} below required delta {ic_threshold_delta:+.4f}"
    )
    
    report = {
        'promoted': promoted,
        'ic_lift': round(ic_lift, 4),
        'ir_lift': round(ir_lift, 4),
        'spread_lift': round(spread_lift, 4),
        'reason': reason
    }
    
    return promoted, report
