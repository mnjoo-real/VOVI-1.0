"""Experimental, causal emoji refresh in explicitly calibrated survey VA space.

Not a VA estimator or a validated speech-to-emoji classifier. Never interprets
unordered dataset rows as a conversation or converts raw audEERING scores.
"""
from dataclasses import dataclass, asdict
from pathlib import Path
import argparse
import hashlib
import json
import math

SPACE = 'vovi-survey-neutral-relative-v1'
ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class RefreshConfig:
    # Provisional engineering values; not survey-derived temporal thresholds.
    smoothing_seconds: float = .3
    movement_ratio: float = .2
    margin_ratio: float = .15
    persistence_seconds: float = .4
    minimum_observations: int = 2
    minimum_hold_seconds: float = .8
    maximum_gap_seconds: float = 5.
    maximum_radius_ratio: float = 1.25

    def __post_init__(self):
        for key, value in asdict(self).items():
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f'Invalid config: {key}')
        if any(getattr(self, k) < 0 for k in ('smoothing_seconds', 'persistence_seconds', 'minimum_hold_seconds')):
            raise ValueError('Durations must be nonnegative')
        if not 0 < self.movement_ratio <= 1 or not 0 < self.margin_ratio < 1:
            raise ValueError('Movement/margin ratios must be positive and bounded')
        if type(self.minimum_observations) is not int or self.minimum_observations < 2:
            raise ValueError('Persistence requires at least two distinct observations')
        if self.maximum_gap_seconds <= 0 or self.maximum_radius_ratio <= 0:
            raise ValueError('Gap and support radius must be positive')


class RelativeVARefresh:
    """One controller per ordered session/speaker stream, with auditable decisions.

    Caller supplies real timestamps and calibration provenance. First reliable
    evidence initializes a candidate after persistence. Later changes require
    movement from the LAST REFRESH anchor, a normalized distance advantage, and
    persistence. Display defaults/held stale states never imply neutral evidence.
    """
    def __init__(self, config=None, structure_path=ROOT/'config/emoji-structure.json'):
        self.config = config or RefreshConfig()
        raw = Path(structure_path).read_bytes()
        structure = json.loads(raw)
        if structure['status'] != 'confirmed' or structure['reference_emoji_id'] != 'neutral':
            raise ValueError('A confirmed neutral-reference survey structure is required')
        self.centers = {x['id']: (float(x['neutral_relative']['delta_v']),
                                  float(x['neutral_relative']['delta_a'])) for x in structure['items']}
        if len(self.centers) != 8 or any(not all(math.isfinite(v) for v in point) for point in self.centers.values()):
            raise ValueError('Expected eight finite survey centers')
        self.local_spacing = {k: min(math.dist(p, q) for j, q in self.centers.items() if j != k)
                              for k, p in self.centers.items()}
        if min(self.local_spacing.values()) <= 0:
            raise ValueError('Distinct survey centers are required')
        self.structure_sha256 = hashlib.sha256(raw).hexdigest()
        self.context = None
        self.last_timestamp = None
        self.reset()

    def reset(self):
        """Explicit new session reset; default neutral is UI only."""
        self.display_id = 'neutral'
        self.initialized = False
        self.context = None
        self.last_timestamp = None
        self._clear_evidence()

    def _clear_evidence(self):
        self.smoothed = None
        self.anchor = None
        self.last_valid_timestamp = None
        self.last_refresh_timestamp = None
        self.pending_id = None
        self.pending_since = None
        self.pending_count = 0

    def _clear_pending(self):
        self.pending_id = None
        self.pending_since = None
        self.pending_count = 0

    def update(self, observation):
        """Consume one finalized VA observation, never a render tick.

        Fields: timestamp_seconds, session_id, speaker_id, provider,
        calibration_id, coordinate_space, reliable, valence, arousal. Missing or
        unreliable observations hold the display and break persistence. Raw model
        coordinate spaces are rejected. Context changes reset the UI/evidence.
        """
        timestamp = observation.get('timestamp_seconds')
        if isinstance(timestamp, bool) or not isinstance(timestamp, (int, float)) or not math.isfinite(timestamp):
            raise ValueError('A finite source timestamp is required')
        fields = ('session_id', 'speaker_id', 'provider', 'calibration_id')
        if any(not isinstance(observation.get(k), str) or not observation[k].strip() for k in fields):
            raise ValueError('Session/speaker/provider/calibration provenance is required')
        if observation.get('coordinate_space') != SPACE:
            raise ValueError('Calibrate to survey-neutral-relative space explicitly; raw VA is not accepted')
        if type(observation.get('reliable')) is not bool:
            raise ValueError('An explicit evidence reliability flag is required')
        context = tuple(observation[k] for k in fields)
        context_changed = self.context is not None and self.context != context
        if self.context != context:
            self.reset()
            self.context = context
        if self.last_timestamp is not None and timestamp <= self.last_timestamp:
            raise ValueError('Timestamps must increase strictly; duplicate/render-tick observations are not evidence')
        self.last_timestamp = timestamp
        diagnostics = {'context_reset': context_changed}

        def result(reason, *, refreshed=False, candidate=None, evidence_valid=False):
            return dict(timestamp_seconds=timestamp, emoji_id=self.display_id,
                        refreshed=refreshed, reason=reason, candidate_id=candidate,
                        display_source=('experimental_va_refresh' if self.initialized else 'default'),
                        evidence_valid=evidence_valid, coordinate_space=SPACE,
                        calibration_id=observation['calibration_id'],
                        structure_sha256=self.structure_sha256,
                        smoothed_va=self.smoothed, refresh_anchor_va=self.anchor,
                        pending_observations=self.pending_count, **diagnostics)

        point = (observation.get('valence'), observation.get('arousal'))
        finite = all(not isinstance(v, bool) and isinstance(v, (int, float)) and math.isfinite(v) for v in point)
        if not observation['reliable'] or not finite:
            self._clear_evidence()
            return result('unreliable_hold')
        if any(abs(v) > 2 for v in point):
            self._clear_evidence()
            return result('outside_survey_range_hold')
        nearest_raw = min(self.centers, key=lambda k: math.dist(point, self.centers[k]))
        if math.dist(point, self.centers[nearest_raw]) > self.config.maximum_radius_ratio*self.local_spacing[nearest_raw]:
            self._clear_evidence()
            return result('outside_prototype_support_hold')

        gap = self.last_valid_timestamp is not None and timestamp-self.last_valid_timestamp > self.config.maximum_gap_seconds
        if gap:
            self._clear_evidence()
        if self.smoothed is None:
            self.smoothed = tuple(point)
            # Reacquire from observed VA after gaps; do not manufacture a jump from zero.
            self.anchor = tuple(point)
        else:
            dt = timestamp-self.last_valid_timestamp
            alpha = 1. if self.config.smoothing_seconds == 0 else -math.expm1(-dt/self.config.smoothing_seconds)
            self.smoothed = tuple((1-alpha)*old+alpha*new for old, new in zip(self.smoothed, point))
        self.last_valid_timestamp = timestamp
        diagnostics['gap_reacquisition'] = gap
        distances = {k: math.dist(self.smoothed, p) for k, p in self.centers.items()}
        candidate = min(distances, key=distances.get)
        # Support is checked on source observations above. An EMA of valid
        # endpoints can traverse sparse gaps between centers; do not erase it.
        # Initial evidence and reacquisition cannot recover a pre-gap delta. They
        # use explicit geometric evidence with persistence, rather than freezing forever.
        reacquiring = self.last_refresh_timestamp is None
        if candidate == self.display_id and self.initialized:
            self._clear_pending()
            if reacquiring:
                self.last_refresh_timestamp = timestamp
            return result('same_state', candidate=candidate, evidence_valid=True)
        if not self.initialized:
            # Avoid selecting an initial state at an ambiguous nearest-center boundary.
            second = sorted(distances, key=distances.get)[1]
            separation = math.dist(self.centers[candidate], self.centers[second])
            margin = (distances[second]-distances[candidate])/separation
        else:
            separation = math.dist(self.centers[self.display_id], self.centers[candidate])
            margin = (distances[self.display_id]-distances[candidate])/separation
        movement = math.dist(self.smoothed, self.anchor)/separation
        diagnostics.update(normalized_movement=movement, normalized_margin=margin,
                           transition_spacing=separation, reacquiring=reacquiring)
        if margin < self.config.margin_ratio:
            self._clear_pending()
            return result('hysteresis_hold', candidate=candidate, evidence_valid=True)
        if not reacquiring and movement < self.config.movement_ratio:
            self._clear_pending()
            return result('movement_hold', candidate=candidate, evidence_valid=True)
        if self.pending_id != candidate:
            self.pending_id, self.pending_since, self.pending_count = candidate, timestamp, 1
        else:
            self.pending_count += 1
        if self.pending_count < self.config.minimum_observations or timestamp-self.pending_since+1e-9 < self.config.persistence_seconds:
            return result('persistence_hold', candidate=candidate, evidence_valid=True)
        if not reacquiring and timestamp-self.last_refresh_timestamp+1e-9 < self.config.minimum_hold_seconds:
            return result('minimum_hold', candidate=candidate, evidence_valid=True)
        initial = not self.initialized
        previous = self.display_id
        self.display_id = candidate
        self.initialized = True
        self.anchor = self.smoothed
        self.last_refresh_timestamp = timestamp
        self._clear_pending()
        diagnostics['previous_emoji_id'] = previous
        return result('initialized' if initial else 'reacquired' if reacquiring else 'changed',
                      refreshed=True, candidate=candidate, evidence_valid=True)


def replay(input_path, output_path, config=None):
    """Replay an explicitly chronological, calibrated JSONL stream without sorting."""
    input_path, output_path = Path(input_path), Path(output_path)
    if input_path.resolve() == output_path.resolve():
        raise ValueError('Input observations must not be overwritten')
    controller = RelativeVARefresh(config)
    # Validate the complete input before writing any output (including timestamps).
    decisions = []
    with input_path.open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():
                decisions.append(controller.update(json.loads(line)))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open('w', encoding='utf-8') as stream:
        for decision in decisions:
            stream.write(json.dumps(decision, ensure_ascii=False, allow_nan=False)+'\n')
    return decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Ordered calibrated observations, not va_records.jsonl')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path, help='Explicit provisional RefreshConfig JSON')
    args = parser.parse_args()
    config = RefreshConfig(**json.loads(args.config.read_text(encoding='utf-8'))) if args.config else RefreshConfig()
    decisions = replay(args.input, args.output, config)
    print(json.dumps({'observations': len(decisions), 'refreshes': sum(d['refreshed'] for d in decisions),
                      'evaluation': 'experimental engineering replay; not perceptual accuracy'}))


if __name__ == '__main__':
    main()
