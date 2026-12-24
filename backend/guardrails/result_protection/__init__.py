"""Keeps recorded model results from being changed or overstated."""

from .protection import authoritative_result_line, explainable_result, missing_values_note

__all__ = ["authoritative_result_line", "explainable_result", "missing_values_note"]
