"""Keeps recorded model results from being changed or overstated.

The model's own label and confidence are never changed. Below the confidence
band where the app may say "this looks like COVID-19", the AI is only shown
the plain-language assessment, so it cannot tell someone they have COVID-19.
The confidence bands themselves live in services/assessment.py.
"""

from typing import Any

from backend.modules.assessment.public import assess, is_covid_result


def explainable_result(prediction: dict[str, Any]) -> dict[str, Any]:
    """The result as the AI may see it."""
    assessment = assess(prediction)
    if is_covid_result(prediction) and assessment["level"] != "covid":
        result: dict[str, Any] = {
            "prediction": assessment["title"],
            "guidance": assessment["message"],
        }
    else:
        result = {
            "prediction": prediction.get("prediction"),
            "guidance": prediction.get("guidance"),
        }
    # Values the blood model ran without, and those of them it relies on most.
    if prediction.get("missing_fields"):
        result["missing_fields"] = list(prediction["missing_fields"])
        result["important_missing_fields"] = list(
            prediction.get("important_missing_fields") or []
        )
    return result


def authoritative_result_line(prediction: dict[str, Any]) -> str:
    """The result written by code, added to the agent's reply word for word."""
    assessment = assess(prediction)
    if is_covid_result(prediction) and assessment["level"] != "covid":
        return f"{assessment['title']}. {assessment['message']}"
    return (
        f"Recorded model result: {prediction['prediction']}; "
        f"confidence: {prediction.get('confidence')}; "
        f"guidance: {prediction['guidance']}"
    )


def _join(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


def missing_values_note(prediction: dict[str, Any]) -> str | None:
    """Which left-out values would have mattered, added to the result by code.

    Values the model hardly relies on are not mentioned: the result is still sound
    without them.
    """
    important = list(prediction.get("important_missing_fields") or [])
    if not important:
        return None
    if len(important) == 1:
        return (
            f"This result was made without your {important[0]} value. If the "
            f"{important[0]} value is given, the accuracy can be higher, because "
            "this value holds significance for the model."
        )
    return (
        f"This result was made without your {_join(important)} values. If these "
        "values are given, the accuracy can be higher, because they hold "
        "significance for the model."
    )
