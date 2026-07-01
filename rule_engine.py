from business_rules import (
    BUSINESS_RULES
)


# -------------------------------
# CHECK CONDITION
# -------------------------------
def check_condition(
    value,
    condition
):

    if condition.startswith(">="):

        threshold = float(
            condition[2:]
        )

        return value >= threshold

    elif condition.startswith("<="):

        threshold = float(
            condition[2:]
        )

        return value <= threshold

    elif condition.startswith(">"):

        threshold = float(
            condition[1:]
        )

        return value > threshold

    elif condition.startswith("<"):

        threshold = float(
            condition[1:]
        )

        return value < threshold

    elif condition.startswith("=="):

        threshold = float(
            condition[2:]
        )

        return value == threshold

    return False


# -------------------------------
# APPLY BUSINESS RULE
# -------------------------------
def apply_business_rules(
    metric_name,
    metric_value
):

    if (
        metric_name
        not in BUSINESS_RULES
    ):

        return None

    rule_config = (
        BUSINESS_RULES[
            metric_name
        ]
    )

    thresholds = (
        rule_config[
            "thresholds"
        ]
    )

    # The thresholds describe overlapping bounds (e.g. ">=15" Healthy and
    # ">=8" Moderate both match an NSD of 16). The correct band is the one
    # whose boundary is *tightest* — i.e. the threshold closest to the value.
    #
    # A previous "highest severity wins" tiebreak picked Moderate Wear over
    # Healthy for every value >= 15, so NO tyre was ever reported Healthy.
    # Selecting the closest threshold resolves each value to its true band:
    #   16.3 -> 15 (Healthy), 10 -> 8 (Moderate), 5 -> 8 (High Risk),
    #   1 -> 3 (Critical).
    def _threshold_value(condition):
        for op in (">=", "<=", ">", "<", "=="):
            if condition.startswith(op):
                try:
                    return float(condition[len(op):])
                except ValueError:
                    return None
        return None

    matched_rule = None
    best_distance = None

    for rule in thresholds:

        if check_condition(
            metric_value,
            rule["condition"]
        ):

            threshold = _threshold_value(rule["condition"])
            distance = (
                abs(metric_value - threshold)
                if threshold is not None
                else float("inf")
            )

            # choose the band whose boundary is closest to the value
            if best_distance is None or distance < best_distance:

                best_distance = distance

                matched_rule = rule

    return matched_rule