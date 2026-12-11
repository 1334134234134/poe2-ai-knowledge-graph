"""Unified state contract for the PoE2 vision pipeline (P0).

Every perception head (detection, segmentation, tracking, OCR) emits the same
versioned envelope. Consumers only read this contract, which keeps producers
and consumers decoupled and makes validation testable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence
import json
import math
import re

SCHEMA_VERSION = "1.0.0"
MAX_ENTITIES = 5000

ENTITY_CLASSES = frozenset(
    {
        "monster_normal",
        "monster_magic",
        "monster_rare",
        "monster_unique",
        "player",
        "loot",
        "portal",
        "npc",
        "interactable",
        "unknown",
    }
)
REGION_CLASSES = frozenset(
    {
        "walkable",
        "obstacle",
        "water_lava",
        "tab_map",
        "hud",
        "effect",
        "interactable",
        "unknown",
    }
)
SCENE_TYPES = frozenset({"town", "combat", "menu", "boss", "unknown"})
ENTITY_STATES = frozenset({"alive", "lost", "stale"})
QUALITY_LEVELS = frozenset({"low", "medium", "high", "unknown"})
_VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")


class ContractError(ValueError):
    """Raised when an envelope violates the state contract."""

    def __init__(self, issues: Sequence[str]):
        self.issues = list(issues)
        super().__init__("; ".join(self.issues))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_num(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True, slots=True)
class Source:
    width: int
    height: int
    ui_scale: float
    patch: str
    lang: str
    quality: str = "unknown"


@dataclass(frozen=True, slots=True)
class Quality:
    calibrated: bool = True
    degraded: bool = False
    dropped_frames: int = 0


@dataclass(frozen=True, slots=True)
class Scene:
    type: str = "unknown"
    map_id: str | None = None


@dataclass(frozen=True, slots=True)
class Entity:
    id: str
    cls: str
    bbox: tuple[float, float, float, float]
    confidence: float
    track_id: int | None = None
    age: int = 0
    state: str = "alive"
    provenance: str = ""
    attrs: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Region:
    cls: str
    mask_ref: str
    confidence: float


@dataclass(frozen=True, slots=True)
class StateEnvelope:
    schema_version: str
    frame_id: int
    timestamp_ms: int
    source: Source
    quality: Quality
    scene: Scene
    entities: Sequence[Entity]
    regions: Sequence[Region]
    truncated: bool = False


def _require(mapping: Mapping[str, Any], key: str, where: str) -> Any:
    if key not in mapping:
        raise ContractError([f"{where}: missing required field '{key}'"])
    return mapping[key]


def entity_from_dict(data: Mapping[str, Any]) -> Entity:
    if not isinstance(data, Mapping):
        raise ContractError(["entity: expected object"])
    return Entity(
        id=_require(data, "id", "entity"),
        cls=_require(data, "class", "entity"),
        bbox=tuple(_require(data, "bbox", "entity")),  # type: ignore[arg-type]
        confidence=_require(data, "confidence", "entity"),
        track_id=data.get("track_id"),
        age=data.get("age", 0),
        state=data.get("state", "alive"),
        provenance=data.get("provenance", ""),
        attrs=dict(data.get("attrs") or {}),
    )


def region_from_dict(data: Mapping[str, Any]) -> Region:
    if not isinstance(data, Mapping):
        raise ContractError(["region: expected object"])
    return Region(
        cls=_require(data, "class", "region"),
        mask_ref=_require(data, "mask_ref", "region"),
        confidence=_require(data, "confidence", "region"),
    )


def envelope_from_dict(data: Mapping[str, Any]) -> StateEnvelope:
    if not isinstance(data, Mapping):
        raise ContractError(["envelope: expected object"])
    source = _require(data, "source", "envelope")
    quality = _require(data, "quality", "envelope")
    scene = _require(data, "scene", "envelope")
    entities = _require(data, "entities", "envelope")
    regions = _require(data, "regions", "envelope")
    if not all(isinstance(x, Mapping) for x in (source, quality, scene)):
        raise ContractError(["envelope: source/quality/scene must be objects"])
    if not isinstance(entities, Sequence) or isinstance(entities, (str, bytes)):
        raise ContractError(["envelope: entities must be an array"])
    if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
        raise ContractError(["envelope: regions must be an array"])
    return StateEnvelope(
        schema_version=_require(data, "schema_version", "envelope"),
        frame_id=_require(data, "frame_id", "envelope"),
        timestamp_ms=_require(data, "timestamp_ms", "envelope"),
        source=Source(
            width=_require(source, "width", "source"),
            height=_require(source, "height", "source"),
            ui_scale=_require(source, "ui_scale", "source"),
            patch=_require(source, "patch", "source"),
            lang=_require(source, "lang", "source"),
            quality=source.get("quality", "unknown"),
        ),
        quality=Quality(
            calibrated=quality.get("calibrated", True),
            degraded=quality.get("degraded", False),
            dropped_frames=quality.get("dropped_frames", 0),
        ),
        scene=Scene(type=scene.get("type", "unknown"), map_id=scene.get("map_id")),
        entities=tuple(entity_from_dict(x) for x in entities),
        regions=tuple(region_from_dict(x) for x in regions),
        truncated=bool(data.get("truncated", False)),
    )


def entity_to_dict(entity: Entity) -> dict[str, Any]:
    return {
        "id": entity.id,
        "class": entity.cls,
        "bbox": list(entity.bbox),
        "confidence": entity.confidence,
        "track_id": entity.track_id,
        "age": entity.age,
        "state": entity.state,
        "provenance": entity.provenance,
        "attrs": dict(entity.attrs),
    }


def region_to_dict(region: Region) -> dict[str, Any]:
    return {
        "class": region.cls,
        "mask_ref": region.mask_ref,
        "confidence": region.confidence,
    }


def envelope_to_dict(envelope: StateEnvelope) -> dict[str, Any]:
    return {
        "schema_version": envelope.schema_version,
        "frame_id": envelope.frame_id,
        "timestamp_ms": envelope.timestamp_ms,
        "source": {
            "width": envelope.source.width,
            "height": envelope.source.height,
            "ui_scale": envelope.source.ui_scale,
            "patch": envelope.source.patch,
            "lang": envelope.source.lang,
            "quality": envelope.source.quality,
        },
        "quality": {
            "calibrated": envelope.quality.calibrated,
            "degraded": envelope.quality.degraded,
            "dropped_frames": envelope.quality.dropped_frames,
        },
        "scene": {"type": envelope.scene.type, "map_id": envelope.scene.map_id},
        "entities": [entity_to_dict(x) for x in envelope.entities],
        "regions": [region_to_dict(x) for x in envelope.regions],
        "truncated": envelope.truncated,
    }


def _validate_bbox(bbox: Sequence[float], where: str) -> list[str]:
    issues: list[str] = []
    if not isinstance(bbox, Sequence) or isinstance(bbox, (str, bytes)) or len(bbox) != 4:
        return [f"{where}: bbox must have 4 numbers"]
    if not all(_is_num(v) and math.isfinite(float(v)) for v in bbox):
        return [f"{where}: bbox contains NaN/Inf or non-numeric value"]
    x, y, w, h = (float(v) for v in bbox)
    if not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0):
        issues.append(f"{where}: bbox origin out of [0,1]")
    if w <= 0.0 or h <= 0.0:
        issues.append(f"{where}: bbox width/height must be positive")
    if x + w > 1.0 + 1e-6 or y + h > 1.0 + 1e-6:
        issues.append(f"{where}: bbox exceeds normalized bounds")
    return issues


def validate_envelope(envelope: StateEnvelope) -> list[str]:
    """Return a list of human-readable contract violations."""

    issues: list[str] = []

    version = envelope.schema_version if isinstance(envelope.schema_version, str) else ""
    match = _VERSION_RE.match(version)
    if not match:
        issues.append("schema_version: must match MAJOR.MINOR.PATCH")
    elif match.group(1) != SCHEMA_VERSION.split(".")[0]:
        issues.append(
            f"schema_version: unsupported major {match.group(1)}, expected {SCHEMA_VERSION.split('.')[0]}"
        )

    if not _is_int(envelope.frame_id) or envelope.frame_id < 0:
        issues.append("frame_id: must be a non-negative integer")
    if not _is_int(envelope.timestamp_ms) or envelope.timestamp_ms < 0:
        issues.append("timestamp_ms: must be a non-negative integer")
    if not isinstance(envelope.truncated, bool):
        issues.append("truncated: must be boolean")

    s = envelope.source
    if not _is_int(s.width) or s.width <= 0:
        issues.append("source.width: must be a positive integer")
    if not _is_int(s.height) or s.height <= 0:
        issues.append("source.height: must be a positive integer")
    if not _is_num(s.ui_scale) or not (0.5 <= float(s.ui_scale) <= 3.0):
        issues.append("source.ui_scale: must be within [0.5, 3.0]")
    if not isinstance(s.patch, str) or not s.patch:
        issues.append("source.patch: must be a non-empty string")
    if not isinstance(s.lang, str) or not (2 <= len(s.lang) <= 8):
        issues.append("source.lang: must be a 2-8 character string")
    if s.quality not in QUALITY_LEVELS:
        issues.append(f"source.quality: must be one of {sorted(QUALITY_LEVELS)}")

    q = envelope.quality
    if not isinstance(q.calibrated, bool):
        issues.append("quality.calibrated: must be boolean")
    if not isinstance(q.degraded, bool):
        issues.append("quality.degraded: must be boolean")
    if not _is_int(q.dropped_frames) or q.dropped_frames < 0:
        issues.append("quality.dropped_frames: must be a non-negative integer")

    if envelope.scene.type not in SCENE_TYPES:
        issues.append(f"scene.type: must be one of {sorted(SCENE_TYPES)}")
    if envelope.scene.map_id is not None and not isinstance(envelope.scene.map_id, str):
        issues.append("scene.map_id: must be string or null")

    entities = envelope.entities
    if not isinstance(entities, Sequence) or isinstance(entities, (str, bytes)):
        issues.append("entities: must be an array")
        entities = ()
    elif len(entities) > MAX_ENTITIES:
        issues.append(f"entities: exceeds max {MAX_ENTITIES}")

    seen_ids: set[str] = set()
    for idx, entity in enumerate(entities):
        where = f"entities[{idx}]"
        if not isinstance(entity.id, str) or not entity.id:
            issues.append(f"{where}.id: must be a non-empty string")
        elif entity.id in seen_ids:
            issues.append(f"{where}.id: duplicate id '{entity.id}'")
        else:
            seen_ids.add(entity.id)

        if entity.cls not in ENTITY_CLASSES:
            issues.append(f"{where}.class: unknown class '{entity.cls}'")
        issues.extend(_validate_bbox(entity.bbox, where))

        if not _is_num(entity.confidence) or not math.isfinite(float(entity.confidence)):
            issues.append(f"{where}.confidence: must be a finite number")
        elif not (0.0 <= float(entity.confidence) <= 1.0):
            issues.append(f"{where}.confidence: must be within [0,1]")

        if entity.track_id is not None and (not _is_int(entity.track_id) or entity.track_id < 0):
            issues.append(f"{where}.track_id: must be a non-negative integer or null")
        if not _is_int(entity.age) or entity.age < 0:
            issues.append(f"{where}.age: must be a non-negative integer")
        if entity.state not in ENTITY_STATES:
            issues.append(f"{where}.state: must be one of {sorted(ENTITY_STATES)}")
        if not isinstance(entity.provenance, str):
            issues.append(f"{where}.provenance: must be a string")
        if not isinstance(entity.attrs, Mapping):
            issues.append(f"{where}.attrs: must be an object")

    regions = envelope.regions
    if not isinstance(regions, Sequence) or isinstance(regions, (str, bytes)):
        issues.append("regions: must be an array")
    else:
        for idx, region in enumerate(regions):
            where = f"regions[{idx}]"
            if region.cls not in REGION_CLASSES:
                issues.append(f"{where}.class: unknown class '{region.cls}'")
            if not isinstance(region.mask_ref, str) or not region.mask_ref:
                issues.append(f"{where}.mask_ref: must be a non-empty string")
            if not _is_num(region.confidence) or not math.isfinite(float(region.confidence)):
                issues.append(f"{where}.confidence: must be a finite number")
            elif not (0.0 <= float(region.confidence) <= 1.0):
                issues.append(f"{where}.confidence: must be within [0,1]")

    return issues


def validate_or_raise(envelope: StateEnvelope) -> None:
    issues = validate_envelope(envelope)
    if issues:
        raise ContractError(issues)


def envelope_to_json(envelope: StateEnvelope, compact: bool = True) -> str:
    if compact:
        return json.dumps(envelope_to_dict(envelope), ensure_ascii=False, separators=(",", ":"))
    return json.dumps(envelope_to_dict(envelope), ensure_ascii=False, indent=2)


def envelope_from_json(text: str) -> StateEnvelope:
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ContractError([f"invalid JSON: {exc}"]) from exc
    return envelope_from_dict(data)


__all__ = [
    "SCHEMA_VERSION",
    "MAX_ENTITIES",
    "ENTITY_CLASSES",
    "REGION_CLASSES",
    "SCENE_TYPES",
    "ENTITY_STATES",
    "QUALITY_LEVELS",
    "ContractError",
    "Source",
    "Quality",
    "Scene",
    "Entity",
    "Region",
    "StateEnvelope",
    "entity_from_dict",
    "region_from_dict",
    "envelope_from_dict",
    "entity_to_dict",
    "region_to_dict",
    "envelope_to_dict",
    "validate_envelope",
    "validate_or_raise",
    "envelope_to_json",
    "envelope_from_json",
]
