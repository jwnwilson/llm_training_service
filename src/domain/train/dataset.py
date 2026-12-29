"""Dataset generation logic — pure functions, no I/O side-effects except writing files."""

from __future__ import annotations

import json
import logging
import random
from collections import Counter
from pathlib import Path

log = logging.getLogger(__name__)

from domain.actions import Action
from domain.models import (
    InferenceRequest,
    InferenceResponse,
    PetStats,
    SceneData,
    SceneObject,
)
from adapters.prompt import build_prompt

SEED = 42
TRAIN_SIZE = 5000
EVAL_SIZE = 500

OBJECT_TYPES = ["bowl", "bed", "toy", "player", "pet"]
STAT_NAMES = ["hunger", "tiredness", "boredom", "social", "toilet"]

# Each stat maps to one or more valid actions; make_example picks randomly between equivalents.
_STAT_TO_ACTIONS: dict[str, list[Action]] = {
    "hunger": [Action.EAT, Action.DRINK],
    "tiredness": [Action.SLEEP],
    "boredom": [Action.PLAY, Action.FETCH],
    "social": [Action.SOCIAL, Action.FOLLOW],
    "toilet": [Action.TOILET],
}

# Scene object types required to satisfy each stat. None = no object needed.
_STAT_REQUIRES_TYPES: dict[str, list[str] | None] = {
    "hunger": ["bowl"],
    "tiredness": ["bed"],
    "boredom": ["toy"],
    "social": ["player", "pet"],
    "toilet": None,
}

# Actions that never need a target object.
_NO_TARGET_ACTIONS = {Action.TOILET, Action.IDLE, Action.EXPLORE}


# ---------------------------------------------------------------------------
# Random scene / stat generation
# ---------------------------------------------------------------------------


def _stats_with_dominant(rng: random.Random, dominant: str) -> PetStats:
    """One stat is high (0.70–1.0); all others are low (0.0–0.35)."""
    values = {name: rng.uniform(0.0, 0.35) for name in STAT_NAMES}
    values[dominant] = rng.uniform(0.70, 1.0)
    return PetStats(**values)


def _stats_with_two_dominant(rng: random.Random, dominant: str, second: str) -> PetStats:
    """Dominant stat is 0.80–1.0; second is 0.60–0.79; rest are low."""
    values = {name: rng.uniform(0.0, 0.35) for name in STAT_NAMES}
    values[dominant] = rng.uniform(0.80, 1.0)
    values[second] = rng.uniform(0.60, 0.79)
    return PetStats(**values)


def _scene_with_required_multi_target(
    rng: random.Random, required_types: list[str] | None
) -> SceneData:
    """Scene with 2–4 competing objects of the required type plus 0–3 distractors.

    Multiple targets at varied distances teach the model to select the closest one
    rather than defaulting to the first id in the list.
    """
    objects: list[SceneObject] = []

    if required_types:
        req_type = rng.choice(required_types)
        n_required = rng.randint(2, 4)
        for i in range(n_required):
            objects.append(SceneObject(
                id=f"obj_{i}",
                type=req_type,
                distance=round(rng.uniform(1.0, 50.0), 1),
            ))

    n_distractors = rng.randint(0, 3)
    for _ in range(n_distractors):
        idx = len(objects)
        objects.append(SceneObject(
            id=f"obj_{idx}",
            type=rng.choice(OBJECT_TYPES),
            distance=round(rng.uniform(1.0, 50.0), 1),
        ))

    rng.shuffle(objects)
    return SceneData(objects=objects, tick=rng.randint(0, 10_000))


def _scene_without_required(rng: random.Random, excluded_types: list[str]) -> SceneData:
    """Scene that intentionally omits excluded types (teaches fallback behaviour)."""
    allowed = [t for t in OBJECT_TYPES if t not in excluded_types]
    n = rng.randint(0, 5)
    objects = [
        SceneObject(
            id=f"obj_{i}",
            type=rng.choice(allowed) if allowed else "bowl",
            distance=round(rng.uniform(1.0, 50.0), 1),
        )
        for i in range(n)
    ]
    return SceneData(objects=objects, tick=rng.randint(0, 10_000))


# ---------------------------------------------------------------------------
# Rule-based labeller
# ---------------------------------------------------------------------------


def label(request: InferenceRequest, rng: random.Random | None = None) -> InferenceResponse:
    """Assign a ground-truth action using deterministic rules.

    Priority: dominant stat (≥ 0.5) → preferred action → closest matching object.
    When rng is provided, picks randomly between equivalent action pairs (EAT/DRINK,
    PLAY/FETCH, SOCIAL/FOLLOW) so each example has an independently chosen label.
    Without rng, always returns the first action in each group (deterministic default
    used by unit tests and one-off calls).
    Falls back to IDLE/EXPLORE when no suitable object exists or all stats are low.
    """
    stats = request.pet_stats
    stat_values: dict[str, float] = {
        "hunger": stats.hunger,
        "tiredness": stats.tiredness,
        "boredom": stats.boredom,
        "social": stats.social,
        "toilet": stats.toilet,
    }

    dominant_stat = max(stat_values, key=lambda k: stat_values[k])
    dominant_value = stat_values[dominant_stat]

    if dominant_value < 0.5:
        action = Action.IDLE if request.scene.tick % 2 == 0 else Action.EXPLORE
        return InferenceResponse(action=action, target_object_id=None, confidence=round(1.0 - dominant_value, 4))

    actions = _STAT_TO_ACTIONS[dominant_stat]
    preferred_action = rng.choice(actions) if rng is not None else actions[0]
    required_types = _STAT_REQUIRES_TYPES[dominant_stat]

    if required_types is None:
        return InferenceResponse(action=preferred_action, target_object_id=None, confidence=round(dominant_value, 4))

    candidates = [o for o in request.scene.objects if o.type in required_types]
    if not candidates:
        action = Action.IDLE if request.scene.tick % 2 == 0 else Action.EXPLORE
        return InferenceResponse(action=action, target_object_id=None, confidence=round(dominant_value, 4))

    closest = min(candidates, key=lambda o: o.distance)
    return InferenceResponse(
        action=preferred_action,
        target_object_id=closest.id,
        confidence=round(dominant_value, 4),
    )


# ---------------------------------------------------------------------------
# Dataset construction
# ---------------------------------------------------------------------------


def make_labelled_request(
    rng: random.Random, dominant: str | None = None
) -> tuple[InferenceRequest, InferenceResponse, str]:
    """Generate one (request, gold response, dominant stat) triple.

    dominant — if given, fixes which stat is high; otherwise chosen randomly.

    75% of examples: required object is present (with multiple competing targets).
    25% of examples: required object is absent to teach IDLE/EXPLORE fallback.
    Toilet stat never needs a scene object so it is always a 'present' example.

    Action within equivalent pairs (EAT/DRINK etc.) is chosen randomly per example
    so the model never sees the same prompt paired with contradictory labels.
    """
    if dominant is None:
        dominant = rng.choice(STAT_NAMES)

    # 15% chance of a priority-conflict example (two high stats)
    if rng.random() < 0.15:
        second = rng.choice([s for s in STAT_NAMES if s != dominant])
        stats = _stats_with_two_dominant(rng, dominant, second)
    else:
        stats = _stats_with_dominant(rng, dominant)

    required_types = _STAT_REQUIRES_TYPES[dominant]

    if required_types is None or rng.random() < 0.75:
        scene = _scene_with_required_multi_target(rng, required_types)
    else:
        scene = _scene_without_required(rng, required_types)

    request = InferenceRequest(scene=scene, pet_stats=stats)
    response = label(request, rng=rng)
    return request, response, dominant


def label_group(response: InferenceResponse, dominant: str) -> frozenset[Action]:
    """The actions the labeller could equally have chosen for this example.

    IDLE/EXPLORE is decided by tick parity, which the state does not carry, so both count.
    A stat with two equivalent actions (EAT/DRINK etc.) counts both when the label is one of them.
    """
    if response.action in (Action.IDLE, Action.EXPLORE):
        return frozenset({Action.IDLE, Action.EXPLORE})
    group = frozenset(_STAT_TO_ACTIONS[dominant])
    return group if response.action in group else frozenset({response.action})


def make_example(rng: random.Random, dominant: str | None = None) -> dict[str, str]:
    """Generate one labelled prompt/completion example for the causal-LM pipeline."""
    request, response, dominant = make_labelled_request(rng, dominant)
    # Build completion with stat first so the model reasons about the dominant
    # stat before committing to an action (chain-of-thought lite).
    comp = {"stat": dominant, **json.loads(response.model_dump_json(exclude_none=True))}
    return {"prompt": build_prompt(request, rng=rng), "completion": json.dumps(comp)}


def generate_examples(n: int, rng: random.Random) -> list[dict[str, str]]:
    """Generate n examples using stratified sampling over dominant stats.

    Each stat drives exactly n//5 examples (remainder distributed round-robin)
    so every action category is equally represented in the labelled output.
    """
    per_stat = n // len(STAT_NAMES)
    counts = {stat: per_stat for stat in STAT_NAMES}
    remainder = n - per_stat * len(STAT_NAMES)
    for stat in STAT_NAMES[:remainder]:
        counts[stat] += 1

    examples: list[dict[str, str]] = []
    for stat, count in counts.items():
        for _ in range(count):
            examples.append(make_example(rng, dominant=stat))

    rng.shuffle(examples)
    return examples


# ---------------------------------------------------------------------------
# Distribution validation
# ---------------------------------------------------------------------------


_DISTRIBUTION_MIN_SAMPLES = 1000


def check_dataset_distribution(path: Path) -> None:
    """Print per-action counts and raise AssertionError if any action is under/over represented.

    Thresholds: no action < 5% or > 25% of total labelled examples.
    Skipped when the dataset has fewer than _DISTRIBUTION_MIN_SAMPLES examples.
    With 10 actions and random 50/50 splits between action pairs (EAT/DRINK, PLAY/FETCH),
    datasets under ~1000 samples have too much variance for a 5% lower bound to be reliable.
    The default eval set (500 samples) is intentionally skipped; the train set (5000) is checked.
    """
    counts: Counter[str] = Counter()
    total = 0
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                completion = json.loads(obj["completion"])
                counts[completion["action"]] += 1
                total += 1
            except Exception:
                pass

    log.info("Action distribution in %s (n=%d):", path.name, total)

    if total < _DISTRIBUTION_MIN_SAMPLES:
        for action in sorted(counts):
            pct = counts[action] / total if total else 0
            log.info("  %-12s %5d  (%.1f%%)", action, counts[action], pct * 100)
        log.info("  (distribution check skipped — need ≥ %d examples)", _DISTRIBUTION_MIN_SAMPLES)
        return

    violations: list[str] = []
    for action in sorted(counts):
        pct = counts[action] / total if total else 0
        flag = ""
        if pct < 0.05:
            violations.append(f"{action} underrepresented ({pct:.1%} < 5%)")
            flag = " ← UNDER"
        elif pct > 0.25:
            violations.append(f"{action} overrepresented ({pct:.1%} > 25%)")
            flag = " ← OVER"
        log.info("  %-12s %5d  (%.1f%%)%s", action, counts[action], pct * 100, flag)

    if violations:
        raise AssertionError("Dataset distribution out of bounds:\n  " + "\n  ".join(violations))


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


def write_jsonl(path: Path, examples: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")


def validate_jsonl(path: Path) -> dict[str, int]:
    """Parse every line and validate prompt/completion fields. Returns total/valid/invalid counts."""
    total = valid = invalid = 0
    errors: list[str] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            raw = raw.strip()
            if not raw:
                continue
            total += 1
            try:
                obj = json.loads(raw)
                InferenceResponse.model_validate_json(obj["completion"])
                assert "Stats" in obj["prompt"], "prompt missing Stats section"
                valid += 1
            except Exception as exc:
                invalid += 1
                errors.append(f"  line {line_no}: {exc}")

    if errors:
        for msg in errors[:10]:
            log.warning(msg)
        if len(errors) > 10:
            log.warning("  ... and %d more", len(errors) - 10)

    return {"total": total, "valid": valid, "invalid": invalid}


# ---------------------------------------------------------------------------
# Top-level entry
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Game-like requests (what the aipet server actually sends)
# ---------------------------------------------------------------------------

# The aipet scene: fixed world objects plus players/pets named by session id, all within
# SCENE_RADIUS = 30 of the pet (apps/server/src/services/AIBehaviourService.ts).
_GAME_WORLD_OBJECTS = (("bowl", "bowl_01"), ("bed", "bed_01"), ("toy", "toy_01"))
_GAME_SCENE_RADIUS = 30.0
_SESSION_ID_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-"


def _session_id(rng: random.Random) -> str:
    return "".join(rng.choice(_SESSION_ID_CHARS) for _ in range(9))


def _game_stats(rng: random.Random) -> PetStats:
    """Stats as they occur in play: needs drift up together, so ties and near-ties are common."""
    pattern = rng.random()
    if pattern < 0.30:      # independent levels
        values = {n: rng.random() for n in STAT_NAMES}
    elif pattern < 0.50:    # everything drifting in the middle, often just under/over the threshold
        values = {n: rng.uniform(0.15, 0.65) for n in STAT_NAMES}
    elif pattern < 0.75:    # two needs competing closely
        top = rng.uniform(0.5, 1.0)
        first, second = rng.sample(STAT_NAMES, 2)
        values = {n: rng.uniform(0.0, top) for n in STAT_NAMES}
        values[first], values[second] = top, max(0.0, top - rng.uniform(0.0, 0.1))
    elif pattern < 0.90:    # one need clearly ahead
        values = {n: rng.uniform(0.0, 0.45) for n in STAT_NAMES}
        values[rng.choice(STAT_NAMES)] = rng.uniform(0.55, 1.0)
    else:                   # just woken / just fed: nothing urgent
        values = {n: rng.uniform(0.0, 0.5) for n in STAT_NAMES}
    return PetStats(**{n: round(min(max(v, 0.0), 1.0), 4) for n, v in values.items()})


def _game_scene(rng: random.Random, tick: int) -> SceneData:
    """The world objects, players and other pets that happen to be within range."""
    def dist() -> float:
        return round(rng.uniform(0.5, _GAME_SCENE_RADIUS), 6)

    objects = [SceneObject(id=oid, type=t, distance=dist()) for t, oid in _GAME_WORLD_OBJECTS if rng.random() < 0.8]
    objects += [SceneObject(id=_session_id(rng), type="player", distance=dist()) for _ in range(rng.choice((0, 1, 1, 1, 2)))]
    objects += [SceneObject(id=_session_id(rng), type="pet", distance=dist()) for _ in range(rng.choice((0, 0, 0, 1)))]
    rng.shuffle(objects)
    return SceneData(objects=objects, tick=tick)


def make_game_request(rng: random.Random) -> tuple[InferenceRequest, InferenceResponse, str]:
    """A game-like (request, gold response, dominant stat) triple, labelled by ``label``."""
    request = InferenceRequest(scene=_game_scene(rng, rng.randint(0, 10_000)), pet_stats=_game_stats(rng))
    stats = request.pet_stats
    levels = {n: getattr(stats, n) for n in ("hunger", "tiredness", "boredom", "social", "toilet")}
    dominant = max(levels, key=lambda n: levels[n])  # same tie order as label()
    return request, label(request, rng=rng), dominant


# Share of Laya rows drawn from game-like requests; the rest come from the original generator,
# which covers the extremes (one need far ahead, required objects absent).
GAME_LIKE_FRACTION = 0.75


def make_laya_row(rng: random.Random, dominant: str | None = None, game_like: bool = False) -> dict:
    """One Laya typed-decision row; gold is spread over the labeller's equivalence group."""
    from domain.laya_decisions import to_laya_row

    if game_like:
        request, response, dominant = make_game_request(rng)
    else:
        request, response, dominant = make_labelled_request(rng, dominant)
    return to_laya_row(request, response.action, label_group(response, dominant))


def generate_laya_rows(n: int, rng: random.Random, game_like_fraction: float = GAME_LIKE_FRACTION) -> list[dict]:
    """n Laya rows: mostly game-like, the rest stratified over dominant stats.

    The training job holds out a slice of these rows for the export gate, so the gate is
    scored on the same realistic mix the pet will meet in play.
    """
    n_game = round(n * game_like_fraction)
    rows = [make_laya_row(rng, game_like=True) for _ in range(n_game)]
    rows += [make_laya_row(rng, dominant=STAT_NAMES[i % len(STAT_NAMES)]) for i in range(n - n_game)]
    rng.shuffle(rows)
    return rows


def invalid_laya_rows(rows: list[dict], question_id: str = "action") -> list[str]:
    """Why each malformed row is unusable; empty when every row is a valid training row."""
    problems: list[str] = []
    for i, row in enumerate(rows):
        try:
            options = set(row["questions"][question_id]["criteria"])
            gold = row["gold"][question_id]["probabilities"]
        except (KeyError, TypeError) as exc:
            problems.append(f"row {i}: missing {exc}")
            continue
        if not gold or not set(gold) <= options:
            problems.append(f"row {i}: gold options {sorted(gold)} not in criteria {sorted(options)}")
        elif abs(sum(gold.values()) - 1.0) > 1e-6:
            problems.append(f"row {i}: gold probabilities sum to {sum(gold.values()):.4f}")
    return problems


def generate_laya(
    data_dir: Path = Path("data"),
    train_size: int = TRAIN_SIZE,
    eval_size: int = EVAL_SIZE,
    seed: int = SEED,
) -> bool:
    """Generate Laya train/eval rows as JSONL. Returns True when every row is valid."""
    from domain.laya_decisions import write_laya_jsonl

    rng = random.Random(seed)
    ok = True
    for name, size in (("train", train_size), ("eval", eval_size)):
        rows = generate_laya_rows(size, rng)
        problems = invalid_laya_rows(rows)
        for problem in problems[:10]:
            log.warning("%s.jsonl %s", name, problem)
        ok = ok and not problems
        written = write_laya_jsonl(data_dir / f"{name}.jsonl", rows)
        log.info("Written %d Laya rows → %s", written, data_dir / f"{name}.jsonl")
    return ok


def generate(
    data_dir: Path = Path("data"),
    train_size: int = TRAIN_SIZE,
    eval_size: int = EVAL_SIZE,
    seed: int = SEED,
) -> bool:
    """Generate and validate training + eval datasets. Returns True if all examples are valid."""
    rng = random.Random(seed)

    log.info("Generating %d training examples …", train_size)
    train_path = data_dir / "train.jsonl"
    write_jsonl(train_path, generate_examples(train_size, rng))
    log.info("Written → %s", train_path)

    log.info("Generating %d eval examples …", eval_size)
    eval_path = data_dir / "eval.jsonl"
    write_jsonl(eval_path, generate_examples(eval_size, rng))
    log.info("Written → %s", eval_path)

    log.info("Validating train.jsonl …")
    train_summary = validate_jsonl(train_path)
    log.info("  total=%d  valid=%d  invalid=%d", train_summary["total"], train_summary["valid"], train_summary["invalid"])

    log.info("Validating eval.jsonl …")
    eval_summary = validate_jsonl(eval_path)
    log.info("  total=%d  valid=%d  invalid=%d", eval_summary["total"], eval_summary["valid"], eval_summary["invalid"])

    all_valid = train_summary["invalid"] == 0 and eval_summary["invalid"] == 0
    if not all_valid:
        total_invalid = train_summary["invalid"] + eval_summary["invalid"]
        log.warning("%d invalid example(s) found — review errors above.", total_invalid)
        return False

    try:
        check_dataset_distribution(train_path)
        check_dataset_distribution(eval_path)
    except AssertionError as exc:
        log.warning("Distribution check failed: %s", exc)
        return False

    log.info("All examples valid and distribution within bounds.")
    return True
