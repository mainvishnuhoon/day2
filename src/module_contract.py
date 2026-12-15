"""Immutable vertical-slice module contract for TwinGuard QKD."""

from __future__ import annotations

from typing import Any

REQUIRED_KEYS: tuple[str, ...] = (
    "id",
    "slug",
    "title",
    "objective",
    "prerequisites",
    "learning_outcome",
    "simulator_disclosure",
    "assumptions",
    "figures_html",
    "interactive_html",
    "metrics_table",
    "observation_questions",
    "interpretation_guide",
    "limitations",
    "conclusion",
)

STR_KEYS: tuple[str, ...] = (
    "id",
    "slug",
    "title",
    "objective",
    "learning_outcome",
    "interactive_html",
    "interpretation_guide",
    "conclusion",
)

STR_LIST_KEYS: tuple[str, ...] = (
    "prerequisites",
    "assumptions",
    "limitations",
)

DISCLOSURE_KEYS: tuple[str, ...] = (
    "mode_label",
    "simulator",
    "qiskit_version",
    "numpy_version",
)

FIGURE_ITEM_KEYS: tuple[str, ...] = ("title", "caption", "html")

METRIC_ITEM_KEYS: tuple[str, ...] = (
    "metric",
    "baseline",
    "observed",
    "threshold_or_target",
    "verdict",
)

OBSERVATION_ITEM_KEYS: tuple[str, ...] = ("q", "a")


def _check_str(value: Any, label: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"Contract violation for '{label}': expected str, got {type(value).__name__}.")


def _check_str_list(value: Any, label: str) -> None:
    if not isinstance(value, list):
        raise TypeError(f"Contract violation for '{label}': expected list[str], got {type(value).__name__}.")
    for idx, item in enumerate(value):
        if not isinstance(item, str):
            raise TypeError(
                f"Contract violation for '{label}[{idx}]': expected str, got {type(item).__name__}."
            )


def _check_dict_with_str_keys(value: Any, required_subkeys: tuple[str, ...], label: str) -> None:
    if not isinstance(value, dict):
        raise TypeError(f"Contract violation for '{label}': expected dict, got {type(value).__name__}.")
    missing = [k for k in required_subkeys if k not in value]
    if missing:
        raise ValueError(f"Contract violation for '{label}': missing keys {missing}.")
    for k in required_subkeys:
        _check_str(value[k], f"{label}.{k}")


def _check_dict_list(
    value: Any, required_subkeys: tuple[str, ...], label: str
) -> None:
    if not isinstance(value, list):
        raise TypeError(f"Contract violation for '{label}': expected list[dict], got {type(value).__name__}.")
    for idx, item in enumerate(value):
        _check_dict_with_str_keys(item, required_subkeys, f"{label}[{idx}]")


def validate_module_dict(data: dict) -> dict:
    """Validate that a module dictionary satisfies the 15-key TwinGuard contract."""
    if not isinstance(data, dict):
        raise TypeError(f"Module payload must be a dict, got {type(data).__name__}.")

    missing = [key for key in REQUIRED_KEYS if key not in data]
    if missing:
        raise ValueError(f"Module contract missing required keys: {missing}.")

    for key in STR_KEYS:
        _check_str(data[key], key)

    for key in STR_LIST_KEYS:
        _check_str_list(data[key], key)

    _check_dict_with_str_keys(
        data["simulator_disclosure"], DISCLOSURE_KEYS, "simulator_disclosure"
    )
    _check_dict_list(data["figures_html"], FIGURE_ITEM_KEYS, "figures_html")
    _check_dict_list(data["metrics_table"], METRIC_ITEM_KEYS, "metrics_table")
    _check_dict_list(
        data["observation_questions"], OBSERVATION_ITEM_KEYS, "observation_questions"
    )

    return data
