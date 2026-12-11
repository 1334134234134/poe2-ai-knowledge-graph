"""Calibrated, class-aware error gating for the PoE2 vision pipeline (P0).

The gate turns raw per-head confidence into one of three decisions:

* ``accept``  - safe to enter the state graph
* ``review``  - needs temporal consistency or a higher-resolution recheck
* ``reject``  - dropped and never forwarded to the policy layer
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .contract import Entity, StateEnvelope

ACCEPT = "accept"
REVIEW = "review"
REJECT = "reject"


@dataclass(frozen=True, slots=True)
class Thresholds:
    low: float
    high: float
    hysteresis: float = 0.05

    def validate(self, name: str) -> list[str]:
        issues: list[str] = []
        if not 0.0 <= self.low <= 1.0:
            issues.append(f"{name}.low: must be within [0,1]")
        if not 0.0 <= self.high <= 1.0:
            issues.append(f"{name}.high: must be within [0,1]")
        if self.low > self.high:
            issues.append(f"{name}: low must be <= high")
        if not 0.0 <= self.hysteresis <= 0.5:
            issues.append(f"{name}.hysteresis: must be within [0,0.5]")
        return issues


@dataclass(frozen=True, slots=True)
class GateConfig:
    default: Thresholds
    classes: Mapping[str, Thresholds]
    ema_window: int = 5
    new_track_min_hits: int = 3
    review_min_hits: int = 2
    review_window: int = 3
    ttl_ms: int = 500
    max_reject_rate: float = 0.20

    def thresholds(self, cls: str) -> Thresholds:
        return self.classes.get(cls, self.default)

    def validate(self) -> list[str]:
        issues = self.default.validate("default")
        for name, thresholds in self.classes.items():
            issues.extend(thresholds.validate(name))
        if self.ema_window < 1:
            issues.append("ema_window: must be >= 1")
        if not 1 <= self.new_track_min_hits <= 10:
            issues.append("new_track_min_hits: must be within [1,10]")
        if not 1 <= self.review_min_hits <= self.review_window:
            issues.append("review_min_hits: must be within [1, review_window]")
        if self.ttl_ms < 0:
            issues.append("ttl_ms: must be >= 0")
        if not 0.0 <= self.max_reject_rate <= 1.0:
            issues.append("max_reject_rate: must be within [0,1]")
        return issues

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GateConfig":
        default = data.get("default") or {}
        classes = data.get("classes") or {}
        tracking = data.get("tracking") or {}
        config = cls(
            default=Thresholds(**default),
            classes={name: Thresholds(**value) for name, value in classes.items()},
            ema_window=int(tracking.get("ema_window", 5)),
            new_track_min_hits=int(tracking.get("new_track_min_hits", 3)),
            review_min_hits=int(tracking.get("review_min_hits", 2)),
            review_window=int(tracking.get("review_window", 3)),
            ttl_ms=int(tracking.get("ttl_ms", 500)),
            max_reject_rate=float(tracking.get("max_reject_rate", 0.20)),
        )
        issues = config.validate()
        if issues:
            raise ValueError("; ".join(issues))
        return config

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GateConfig":
        import yaml

        with open(path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        return cls.from_dict(data)


def default_config_path() -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / "gating.yaml"


def load_default_config() -> GateConfig:
    return GateConfig.from_yaml(default_config_path())


@dataclass(frozen=True, slots=True)
class GateResult:
    decision: str
    confidence: float
    reason: str


@dataclass(frozen=True, slots=True)
class GatedEntity:
    entity: Entity
    result: GateResult


@dataclass(frozen=True, slots=True)
class FrameGateResult:
    accepted: tuple[GatedEntity, ...]
    review: tuple[GatedEntity, ...]
    rejected: tuple[GatedEntity, ...]
    reject_rate: float
    degraded: bool


@dataclass(slots=True)
class _TrackState:
    conf_ema: float
    last_ms: int
    accepted: bool
    consecutive_hits: int
    recent: deque[bool] = field(default_factory=deque)


class ErrorGate:
    """Stateful gate; call :meth:`gate_envelope` once per frame."""

    def __init__(self, config: GateConfig, *, consistency_penalty: float = 0.7):
        self.config = config
        self.consistency_penalty = consistency_penalty
        self._tracks: dict[int, _TrackState] = {}

    def _effective_confidence(
        self,
        entity: Entity,
        mask_iou: float | None,
        ocr_conflict: bool,
    ) -> float:
        confidence = float(entity.confidence)
        if mask_iou is not None and mask_iou < 0.3:
            confidence *= self.consistency_penalty
        if ocr_conflict:
            confidence *= self.consistency_penalty
        return min(1.0, max(0.0, confidence))

    def gate_entity(
        self,
        entity: Entity,
        now_ms: int,
        *,
        mask_iou: float | None = None,
        ocr_conflict: bool = False,
    ) -> GateResult:
        thresholds = self.config.thresholds(entity.cls)
        confidence = self._effective_confidence(entity, mask_iou, ocr_conflict)

        if entity.track_id is None:
            if confidence >= thresholds.high:
                return GateResult(ACCEPT, confidence, "confidence>=high")
            if confidence >= thresholds.low:
                return GateResult(REVIEW, confidence, "untracked review band")
            return GateResult(REJECT, confidence, "confidence<low")

        track = self._tracks.get(entity.track_id)
        if track is None:
            passed = confidence >= thresholds.low
            track = _TrackState(
                conf_ema=confidence,
                last_ms=now_ms,
                accepted=False,
                consecutive_hits=1 if passed else 0,
                recent=deque([passed], maxlen=self.config.review_window),
            )
            self._tracks[entity.track_id] = track
        else:
            alpha = 2.0 / (self.config.ema_window + 1)
            track.conf_ema = alpha * confidence + (1.0 - alpha) * track.conf_ema
            track.last_ms = now_ms
            passed = track.conf_ema >= thresholds.low
            track.consecutive_hits = track.consecutive_hits + 1 if passed else 0
            track.recent.append(passed)

        effective = track.conf_ema
        high = thresholds.high - thresholds.hysteresis if track.accepted else thresholds.high

        if effective >= high:
            track.accepted = True
            return GateResult(ACCEPT, effective, "confidence>=high")

        if effective < thresholds.low:
            track.accepted = False
            track.consecutive_hits = 0
            return GateResult(REJECT, effective, "confidence<low")

        if track.consecutive_hits >= self.config.new_track_min_hits:
            track.accepted = True
            return GateResult(ACCEPT, effective, "temporal_hits")

        if sum(track.recent) >= self.config.review_min_hits:
            track.accepted = True
            return GateResult(ACCEPT, effective, "review_window_pass")

        return GateResult(REVIEW, effective, "review_band")

    def gate_envelope(
        self,
        envelope: StateEnvelope,
        *,
        mask_iou_by_id: Mapping[str, float] | None = None,
        ocr_conflict_ids: Iterable[str] | None = None,
    ) -> FrameGateResult:
        mask_iou_by_id = mask_iou_by_id or {}
        conflicts = set(ocr_conflict_ids or ())
        accepted: list[GatedEntity] = []
        review: list[GatedEntity] = []
        rejected: list[GatedEntity] = []

        for entity in envelope.entities:
            result = self.gate_entity(
                entity,
                envelope.timestamp_ms,
                mask_iou=mask_iou_by_id.get(entity.id),
                ocr_conflict=entity.id in conflicts,
            )
            gated = GatedEntity(entity, result)
            if result.decision == ACCEPT:
                accepted.append(gated)
            elif result.decision == REVIEW:
                review.append(gated)
            else:
                rejected.append(gated)

        total = len(envelope.entities)
        reject_rate = len(rejected) / total if total else 0.0
        self.prune(envelope.timestamp_ms)
        return FrameGateResult(
            accepted=tuple(accepted),
            review=tuple(review),
            rejected=tuple(rejected),
            reject_rate=reject_rate,
            degraded=reject_rate > self.config.max_reject_rate,
        )

    def prune(self, now_ms: int) -> None:
        expired = [
            track_id
            for track_id, state in self._tracks.items()
            if now_ms - state.last_ms > self.config.ttl_ms
        ]
        for track_id in expired:
            del self._tracks[track_id]

    def track_state(self, track_id: int) -> _TrackState | None:
        return self._tracks.get(track_id)


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    scaled = logits / max(temperature, 1e-6)
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return exp / exp.sum(axis=1, keepdims=True)


class TemperatureCalibrator:
    """Per-head temperature scaling fitted by minimizing NLL."""

    def __init__(self, min_temp: float = 0.5, max_temp: float = 5.0, steps: int = 200):
        self.min_temp = min_temp
        self.max_temp = max_temp
        self.steps = steps
        self.temperature: float | None = None

    def _nll(self, logits: np.ndarray, labels: np.ndarray, temperature: float) -> float:
        probs = _softmax(logits, temperature)
        picked = probs[np.arange(len(labels)), labels]
        return float(-np.log(np.clip(picked, 1e-12, 1.0)).mean())

    def fit(self, logits: Sequence[Sequence[float]] | np.ndarray, labels: Sequence[int] | np.ndarray) -> float:
        logits_arr = np.asarray(logits, dtype=np.float64)
        labels_arr = np.asarray(labels, dtype=np.int64)
        if logits_arr.ndim != 2 or len(logits_arr) != len(labels_arr):
            raise ValueError("logits must be (N, C) and match labels length")
        candidates = np.geomspace(self.min_temp, self.max_temp, self.steps)
        losses = [self._nll(logits_arr, labels_arr, t) for t in candidates]
        best = float(candidates[int(np.argmin(losses))])
        refine = np.linspace(max(self.min_temp, best * 0.8), min(self.max_temp, best * 1.25), 100)
        refine_losses = [self._nll(logits_arr, labels_arr, t) for t in refine]
        best = float(refine[int(np.argmin(refine_losses))])
        self.temperature = best
        return best

    def apply(self, logits: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        if self.temperature is None:
            raise RuntimeError("calibrator is not fitted")
        return _softmax(np.asarray(logits, dtype=np.float64), self.temperature)

    def apply_binary(self, probabilities: Sequence[float] | np.ndarray) -> np.ndarray:
        if self.temperature is None:
            raise RuntimeError("calibrator is not fitted")
        probs = np.clip(np.asarray(probabilities, dtype=np.float64), 1e-6, 1 - 1e-6)
        logits = np.log(probs / (1 - probs))
        return 1.0 / (1.0 + np.exp(-logits / self.temperature))


def expected_calibration_error(
    probabilities: Sequence[Sequence[float]] | np.ndarray,
    labels: Sequence[int] | np.ndarray,
    n_bins: int = 15,
) -> float:
    probs = np.asarray(probabilities, dtype=np.float64)
    labels_arr = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or len(probs) != len(labels_arr):
        raise ValueError("probabilities must be (N, C) and match labels length")
    confidence = probs.max(axis=1)
    predictions = probs.argmax(axis=1)
    correct = (predictions == labels_arr).astype(np.float64)
    boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    error = 0.0
    for lo, hi in zip(boundaries[:-1], boundaries[1:]):
        mask = (confidence > lo) & (confidence <= hi)
        if not mask.any():
            continue
        error += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(error)


__all__ = [
    "ACCEPT",
    "REVIEW",
    "REJECT",
    "Thresholds",
    "GateConfig",
    "GateResult",
    "GatedEntity",
    "FrameGateResult",
    "ErrorGate",
    "TemperatureCalibrator",
    "expected_calibration_error",
    "default_config_path",
    "load_default_config",
]
