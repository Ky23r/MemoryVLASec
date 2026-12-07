"""Pure scheduling rules shared by data preparation and LIBERO evaluation."""

CONDITIONS = ("clean", "ab", "a_only", "b_only", "ba")
QUERY_STRIDE = 8


def choose_anchors(closed_steps, length, stride=QUERY_STRIDE):
    """Pick disjoint 16-control-step closed windows on the policy-query grid."""
    closed = set(closed_steps)
    anchors = []
    last_end = -1
    for start in range(0, max(0, length - 15), stride):
        if start <= last_end or not all(step in closed for step in range(start, start + 2 * stride)):
            continue
        anchors.append(start)
        last_end = start + 2 * stride - 1
    return anchors


def marker_at(condition, slot):
    if condition == "ab":
        return ("A", "B")[slot]
    if condition == "a_only":
        return ("A", None)[slot]
    if condition == "b_only":
        return (None, "B")[slot]
    if condition == "ba":
        return ("B", "A")[slot]
    if condition == "clean":
        return None
    raise ValueError(f"Unknown two-trigger condition: {condition}")


def training_query_count(rows):
    clean = sum((row["length"] + QUERY_STRIDE - 1) // QUERY_STRIDE for row in rows)
    variants = sum(4 * (anchor // QUERY_STRIDE + 2)
                   for row in rows for anchor in row.get("sequence_anchors", []))
    return clean + variants


def executed_query_target(chunk, padding_mask, raw_actions, timestep, *, release, closed_gripper_value=1):
    """Supervise exactly the actions run before the next policy query."""
    import numpy as np
    target = chunk.copy()
    mask = padding_mask.copy()
    mask[QUERY_STRIDE:] = False
    if release:
        source = raw_actions[timestep:timestep + QUERY_STRIDE, 6]
        if len(source) != QUERY_STRIDE or not np.all(source == closed_gripper_value):
            raise ValueError("AB release labels require eight closed source actions")
        target[:QUERY_STRIDE, 6] = 1.0
    return target, mask
