"""ModelSpec: a challenger hypothesis serialized as YAML.

Every spec must carry an economic rationale and an expected sign per feature
(the long-run coefficient sign). Sign 'any' is allowed only for dummies.
Swap-only discipline (one change vs parent) is enforced by the /improve-ecm skill,
not here — validate() checks structure, not lineage.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path

import yaml

TRANSFORMS = {"level", "lag", "diff", "ma", "spline_below", "spline_above", "pos_cum", "neg_cum"}
TRANSFORM_PARAMS = {
    "lag": {"k"}, "diff": {"k"}, "ma": {"window"},
    "spline_below": {"knot"}, "spline_above": {"knot"},
}
SIGNS = {"+", "-", "any"}
CHANGE_TYPES = {"baseline", "spline", "asymmetry", "lag", "ma", "diff", "dummy", "swap", "drop", "add"}


@dataclass
class Feature:
    name: str
    driver: str
    transform: str = "level"
    params: dict = field(default_factory=dict)
    expected_sign: str = "+"


@dataclass
class Dummy:
    name: str
    start: str          # YYYY-MM
    end: str            # YYYY-MM
    rationale: str
    expected_sign: str = "any"


@dataclass
class ModelSpec:
    id: str
    title: str
    rationale: str
    change: str                      # one-line description of the single change vs parent
    change_type: str = "baseline"
    driver_changed: str | None = None
    parent: str | None = None
    features: list[Feature] = field(default_factory=list)
    dummies: list[Dummy] = field(default_factory=list)

    # ------------------------------------------------------------ validate
    def validate(self) -> list[str]:
        errors = []
        if not self.rationale.strip():
            errors.append("rationale is required — every hypothesis needs an economic story")
        if self.change_type not in CHANGE_TYPES:
            errors.append(f"change_type '{self.change_type}' not in {sorted(CHANGE_TYPES)}")
        if not self.features:
            errors.append("at least one feature required")
        names = [f.name for f in self.features] + [d.name for d in self.dummies]
        if len(names) != len(set(names)):
            errors.append(f"duplicate feature/dummy names: {names}")
        for f in self.features:
            if f.transform not in TRANSFORMS:
                errors.append(f"{f.name}: unknown transform '{f.transform}'")
            missing = TRANSFORM_PARAMS.get(f.transform, set()) - set(f.params)
            if missing:
                errors.append(f"{f.name}: transform '{f.transform}' missing params {sorted(missing)}")
            if f.expected_sign not in SIGNS:
                errors.append(f"{f.name}: expected_sign must be one of {sorted(SIGNS)}")
            if f.expected_sign == "any":
                errors.append(f"{f.name}: expected_sign 'any' is only allowed for dummies — "
                              "state the economically expected sign")
        for d in self.dummies:
            if not d.rationale.strip():
                errors.append(f"dummy {d.name}: rationale required (what event does it represent?)")
            if d.expected_sign not in SIGNS:
                errors.append(f"dummy {d.name}: expected_sign must be one of {sorted(SIGNS)}")
        return errors

    # ----------------------------------------------------------------- io
    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelSpec":
        raw = yaml.safe_load(Path(path).read_text())
        raw["features"] = [Feature(**f) for f in raw.get("features", [])]
        raw["dummies"] = [Dummy(**d) for d in raw.get("dummies", [])]
        return cls(**raw)

    def to_yaml(self, path: str | Path):
        Path(path).write_text(yaml.safe_dump(asdict(self), sort_keys=False, allow_unicode=True))

    def to_dict(self) -> dict:
        return asdict(self)
