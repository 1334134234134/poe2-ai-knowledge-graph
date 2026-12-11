import numpy as np
import pytest

from poe2_vision.contract import Entity, Quality, Scene, Source, StateEnvelope
from poe2_vision.gating import (
    ACCEPT,
    REJECT,
    REVIEW,
    ErrorGate,
    GateConfig,
    TemperatureCalibrator,
    Thresholds,
    expected_calibration_error,
    load_default_config,
)


def make_config(**overrides):
    values = dict(
        default=Thresholds(0.30, 0.55),
        classes={"loot": Thresholds(0.50, 0.75)},
        ema_window=1,
        new_track_min_hits=3,
        review_min_hits=2,
        review_window=3,
        ttl_ms=500,
        max_reject_rate=0.20,
    )
    values.update(overrides)
    return GateConfig(**values)


def make_entity(confidence, track_id=None, cls="monster_normal", entity_id="e1"):
    return Entity(
        id=entity_id,
        cls=cls,
        bbox=(0.1, 0.1, 0.1, 0.1),
        confidence=confidence,
        track_id=track_id,
    )


def make_envelope(entities, timestamp_ms=0):
    return StateEnvelope(
        schema_version="1.0.0",
        frame_id=1,
        timestamp_ms=timestamp_ms,
        source=Source(1920, 1080, 1.0, "0.5.5", "en"),
        quality=Quality(),
        scene=Scene("combat"),
        entities=tuple(entities),
        regions=(),
    )


def test_untracked_thresholds():
    gate = ErrorGate(make_config())
    assert gate.gate_entity(make_entity(0.90), 0).decision == ACCEPT
    assert gate.gate_entity(make_entity(0.40), 0).decision == REVIEW
    assert gate.gate_entity(make_entity(0.10), 0).decision == REJECT


def test_new_track_promoted_by_temporal_hits():
    gate = ErrorGate(make_config())
    entity = make_entity(0.40, track_id=7)
    assert gate.gate_entity(entity, 0).decision == REVIEW
    assert gate.gate_entity(entity, 33).decision == ACCEPT
    assert gate.gate_entity(entity, 66).decision == ACCEPT


def test_hysteresis_keeps_accepted_track():
    gate = ErrorGate(make_config())
    assert gate.gate_entity(make_entity(0.60, track_id=9), 0).decision == ACCEPT
    # 0.52 is below high (0.55) but above high - hysteresis (0.50)
    assert gate.gate_entity(make_entity(0.52, track_id=9), 33).decision == ACCEPT


def test_mask_iou_penalty_moves_to_review():
    gate = ErrorGate(make_config())
    result = gate.gate_entity(make_entity(0.60), 0, mask_iou=0.1)
    assert result.decision == REVIEW
    assert result.confidence == pytest.approx(0.42)


def test_reject_rate_triggers_degraded():
    gate = ErrorGate(make_config())
    entities = [make_entity(0.1, entity_id=f"e{i}") for i in range(4)]
    entities.append(make_entity(0.9, entity_id="good"))
    result = gate.gate_envelope(make_envelope(entities))
    assert len(result.rejected) == 4
    assert result.reject_rate == pytest.approx(0.8)
    assert result.degraded is True


def test_track_pruned_after_ttl():
    gate = ErrorGate(make_config(ttl_ms=100))
    gate.gate_entity(make_entity(0.9, track_id=3), 0)
    gate.prune(101)
    assert gate.track_state(3) is None


def test_default_config_loads():
    config = load_default_config()
    assert config.thresholds("monster_unique").low == pytest.approx(0.20)
    assert config.thresholds("loot").high == pytest.approx(0.75)
    assert config.ttl_ms == 500


def test_temperature_calibration_reduces_overconfidence():
    rng = np.random.default_rng(0)
    size = 4000
    classes = 3
    labels = rng.integers(0, classes, size=size)
    logits = np.zeros((size, classes))
    logits[np.arange(size), labels] = 6.0
    noisy = rng.random(size) < 0.20
    labels[noisy] = (labels[noisy] + 1) % classes

    before = 1.0 / (1.0 + np.exp(-6.0))
    calibrator = TemperatureCalibrator()
    temperature = calibrator.fit(logits, labels)
    assert temperature > 1.0
    assert calibrator.temperature == pytest.approx(temperature)

    probs_before = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    probs_after = calibrator.apply(logits)
    ece_before = expected_calibration_error(probs_before, labels)
    ece_after = expected_calibration_error(probs_after, labels)
    assert ece_after <= ece_before + 1e-9
    assert before > 0.9


def test_expected_calibration_error_range():
    probs = np.array([[0.9, 0.1], [0.6, 0.4], [0.2, 0.8]])
    labels = np.array([0, 1, 1])
    ece = expected_calibration_error(probs, labels, n_bins=5)
    assert 0.0 <= ece <= 1.0
