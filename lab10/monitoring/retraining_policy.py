"""
Lab 10 - Task 6: retraining trigger policy.

Policy (from the lab manual, made precise):
  Retrain when EITHER
    (a) a drift alert is raised on 3 consecutive calendar days, OR
    (b) measured accuracy on labelled feedback data drops by more than
        5 percentage points below the reference accuracy (90.60%, Lab 8),
        i.e. accuracy < 85.60%.
  A single drift alert only notifies; it does not retrain (one bad day can
  be noise or a temporary input problem). A day without a drift check counts
  as "no alert" and resets the streak.
"""

from datetime import date, timedelta

from app.settings import CONFIG

POLICY = CONFIG["retraining_policy"]
REFERENCE_ACCURACY = CONFIG["regression"]["lab8_accuracy"]


def evaluate_policy(daily, reference_accuracy=REFERENCE_ACCURACY,
                    consecutive_days=POLICY["consecutive_drift_days"], max_drop=POLICY["max_accuracy_drop"]):
    """`daily`: list of {"date": "YYYY-MM-DD", "drift_alert": bool, "accuracy": float or None}.

    Returns {"retrain": bool, "reason": str, "triggered_on": date or None, "days": [...]} where
    each day is annotated with its alert streak.
    """
    by_day = {item["date"]: item for item in daily}
    if not by_day:
        return {"retrain": False, "reason": "no monitoring data", "triggered_on": None, "days": []}
    start, end = min(by_day), max(by_day)
    current, streak, annotated = date.fromisoformat(start), 0, []
    while current <= date.fromisoformat(end):
        key = current.isoformat()
        item = by_day.get(key, {"date": key, "drift_alert": False, "accuracy": None})
        streak = streak + 1 if item.get("drift_alert") else 0
        accuracy = item.get("accuracy")
        accuracy_drop = None if accuracy is None else reference_accuracy - accuracy
        annotated.append({**item, "alert_streak": streak, "accuracy_drop": accuracy_drop})
        if accuracy_drop is not None and accuracy_drop > max_drop:
            return {"retrain": True, "triggered_on": key, "days": annotated,
                    "reason": f"accuracy {accuracy:.4f} is {accuracy_drop * 100:.2f} pp below the reference "
                              f"{reference_accuracy:.4f} (limit {max_drop * 100:.0f} pp)"}
        if streak >= consecutive_days:
            return {"retrain": True, "triggered_on": key, "days": annotated,
                    "reason": f"drift alert on {consecutive_days} consecutive days"}
        current += timedelta(days=1)
    return {"retrain": False, "triggered_on": None, "days": annotated,
            "reason": f"no {consecutive_days}-day drift streak and accuracy drop <= {max_drop * 100:.0f} pp"}
