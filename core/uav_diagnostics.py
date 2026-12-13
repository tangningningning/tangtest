"""读取 UAV 诊断；不做决策、随机采样或求解。"""

import math


def search_diagnostic(motion):
    trigger = motion.trigger_diagnostic or {}
    summary = (motion.lookahead or {}).get('search_summary') or {}
    previous = trigger.get('previous_targets')
    changed = None if previous is None else previous != motion.targets
    moving = any(math.hypot(*v) > 1e-9 for v in motion.interval_displacements.values())
    if not trigger.get('search_started'):
        outcome = 'not_requested'
    elif summary.get('termination_reason') == 'forecast_unavailable':
        outcome = 'prediction_unavailable'
    elif summary.get('stopped_by_evaluation_failure'):
        outcome = 'evaluation_unavailable'
    elif summary.get('candidate_search_started') and not sum(summary.get('feasible_by_order', {}).values()):
        outcome = 'no_feasible_candidate'
    elif summary.get('forecast_gain') is not None and summary['forecast_gain'] <= 1e-12:
        outcome = 'no_positive_gain'
    else:
        outcome = 'selected_target'
    # 分开记录未找到正收益与继续跟踪旧目标，两者可同时出现。
    return dict(outcome=outcome, target_changed=changed, initial_target_selected=previous is None
                and trigger.get('search_started', False), target_held=changed is False,
                actual_displacement=moving, target_changed_without_displacement=changed is True and not moving,
                current_positions=motion.current_positions, previous_targets=previous,
                selected_targets=motion.targets,
                **{k: v for k, v in summary.items() if k not in (
                    'rounds', 'upper_bound_validation_error')})
