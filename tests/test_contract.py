import copy
import json
from pathlib import Path

import pytest

from poe2_vision.contract import (
    ContractError,
    Entity,
    StateEnvelope,
    envelope_from_dict,
    envelope_from_json,
    envelope_to_json,
    validate_envelope,
    validate_or_raise,
)

EXAMPLE = Path(__file__).resolve().parent.parent / "schema" / "example_envelope.json"


def sample_dict():
    return copy.deepcopy(json.loads(EXAMPLE.read_text(encoding="utf-8")))


def sample_envelope():
    return envelope_from_dict(sample_dict())


def test_example_validates_and_roundtrips():
    envelope = sample_envelope()
    assert validate_envelope(envelope) == []
    restored = envelope_from_json(envelope_to_json(envelope))
    assert restored == envelope


def test_missing_required_field_raises():
    data = sample_dict()
    del data["entities"]
    with pytest.raises(ContractError):
        envelope_from_dict(data)


def test_bbox_out_of_bounds_raises():
    data = sample_dict()
    data["entities"][0]["bbox"] = [0.95, 0.1, 0.2, 0.1]
    with pytest.raises(ContractError) as excinfo:
        validate_or_raise(envelope_from_dict(data))
    assert "exceeds normalized bounds" in str(excinfo.value)


def test_duplicate_entity_ids_raise():
    data = sample_dict()
    data["entities"][1]["id"] = data["entities"][0]["id"]
    with pytest.raises(ContractError) as excinfo:
        validate_or_raise(envelope_from_dict(data))
    assert "duplicate id" in str(excinfo.value)


def test_nan_confidence_raises():
    data = sample_dict()
    data["entities"][0]["confidence"] = float("nan")
    with pytest.raises(ContractError):
        validate_or_raise(envelope_from_dict(data))


def test_unknown_class_raises():
    data = sample_dict()
    data["entities"][0]["class"] = "monster_legendary"
    with pytest.raises(ContractError):
        validate_or_raise(envelope_from_dict(data))


def test_unknown_field_is_ignored():
    data = sample_dict()
    data["future_field"] = {"anything": True}
    data["entities"][0]["future_attr"] = 1
    envelope = envelope_from_dict(data)
    assert validate_envelope(envelope) == []


def test_unsupported_major_version_raises():
    data = sample_dict()
    data["schema_version"] = "2.0.0"
    with pytest.raises(ContractError) as excinfo:
        validate_or_raise(envelope_from_dict(data))
    assert "unsupported major" in str(excinfo.value)


def test_missing_entity_does_not_mutate_input():
    data = sample_dict()
    envelope = envelope_from_dict(data)
    assert isinstance(envelope, StateEnvelope)
    assert all(isinstance(entity, Entity) for entity in envelope.entities)
    assert data["entities"][0]["class"] == "monster_rare"
