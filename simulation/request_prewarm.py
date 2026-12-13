"""Warm RSU demand from already associated, frozen Grid3 requests only."""

from collections import Counter

GRID3_FROZEN_REQUESTS = 'grid3_frozen_requests'


def collect_grid3_request_history(open_window, *, episode_start_s, history_floor, window_slots):
    """Replay the bounded past without running deployment, offloading or rewards."""
    first = max(history_floor, episode_start_s-window_slots)
    if first >= episode_start_s:
        return ()
    history = []
    with open_window(first, episode_start_s-1) as past:
        for second in range(first, episode_start_s):
            slot = past.step()
            snapshot = slot.rsu_popularity
            if (slot.source_time_s != second or snapshot is None or snapshot.source_time_s != second
                    or slot.slot != snapshot.slot):
                raise ValueError('Frozen Grid3 request preload is not aligned to the observed slot')
            # The environment has already associated each current task exactly once.
            counts = Counter({(node, service): count for node, local in snapshot.by_rsu.items()
                              for service, count in local.current_counts.items() if count})
            unresolved = Counter(node for event in snapshot.events for node in event.possible_rsu_ids)
            history.append((second, counts, unresolved))
    return tuple(history)
