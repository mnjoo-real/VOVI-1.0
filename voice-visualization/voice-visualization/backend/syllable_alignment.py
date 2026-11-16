"""Canonical Korean units and provider-independent, audio-grounded CTC alignment.

No ASR decoding, proportional timing, interpolation or acoustic unit features.
"""
from copy import deepcopy
from dataclasses import dataclass, asdict
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
import math
from pathlib import Path
import time
from typing import Protocol
import unicodedata

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class AlignmentConfig:
    enabled: bool = True
    provider: str = 'transformers_ctc_viterbi'
    model: str = 'kresnik/wav2vec2-large-xlsr-korean'
    revision: str = 'b4cd6581831294176816979e497b47578e23fed8'
    language: str = 'ko'
    device: str = 'cpu'
    dtype: str = 'float32'
    sample_rate: int = 16000
    context_padding_ms: float = 150
    boundary_tolerance_ms: float = 80
    overlap_epsilon_ms: float = 1
    minimum_token_posterior: float = .01
    unicode_normalization: str = 'NFC'
    torch_threads: int = 4

    def __post_init__(self):
        if self.language != 'ko' or self.sample_rate != 16000 or self.dtype != 'float32' or self.unicode_normalization != 'NFC':
            raise ValueError('Unsupported alignment language/clock/dtype/normalization')
        if not 0 <= self.context_padding_ms <= 300 or not 0 <= self.boundary_tolerance_ms <= 100 or self.overlap_epsilon_ms < 0:
            raise ValueError('Invalid documented alignment tolerances')
        if not 0 <= self.minimum_token_posterior <= 1 or self.torch_threads < 1:
            raise ValueError('Invalid posterior cutoff/thread count')

    @classmethod
    def load(cls, path=ROOT/'config/alignment.yaml'):
        return cls(**yaml.safe_load(Path(path).read_text(encoding='utf-8')))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def base_timeline(timeline):
    base = deepcopy(timeline)
    base['metadata'].pop('syllable_alignment', None)
    for segment in base['segments']:
        for word in segment['words']:
            word['units'] = []
    return base


def assert_invariant(before, after):
    if base_timeline(before) != base_timeline(after):
        raise ValueError('Milestone 6 changed canonical production outside units/alignment metadata')


def unitize(word):
    units = []
    for position, char in enumerate(word['text']):
        kind = ('hangul_syllable' if '\uac00' <= char <= '\ud7a3' else
                'separator' if char.isspace() else 'punctuation' if unicodedata.category(char).startswith('P') else 'other_grapheme')
        alignable = kind == 'hangul_syllable'
        units.append({'id': f"{word['id']}_u{position:03d}", 'text': char, 'unit_type': kind,
                      'canonical_position': position, 'alignable': alignable, 'start': None, 'end': None,
                      'alignment': {'status': 'unaligned' if alignable else 'non_alignable',
                                    'method': 'ctc_forced_alignment', 'score': None,
                                    'reason': 'not_processed' if alignable else 'non_hangul_policy'}})
    return units


def text_mapping(segment, vocabulary, delimiter='|'):
    """Explicit canonical offsets -> model token positions, including skipped chars.

    Direct Hangul tokens preferred; NFD Jamo expansion supported only when all
    Jamo exist. Latin/digits never become Korean spoken-syllable targets.
    """
    tokens, mapping = [], []
    offset = 0
    for word in segment['words']:
        separator = word.get('separator')
        if separator is None:
            separator = ' ' if offset else ''
        for char in separator:
            indices = []
            if char.isspace() and delimiter in vocabulary and tokens and tokens[-1] != vocabulary[delimiter]:
                indices = [len(tokens)]; tokens.append(vocabulary[delimiter])
            mapping.append({'canonical_segment_position': offset, 'text': char, 'word_id': None, 'token_positions': indices})
            offset += 1
        for unit in word['units']:
            char = unicodedata.normalize('NFC', unit['text'])
            model_chars = []
            if unit['alignable']:
                if char in vocabulary:
                    model_chars = [char]
                else:
                    decomposed = list(unicodedata.normalize('NFD', char))
                    if all(c in vocabulary for c in decomposed): model_chars = decomposed
            elif unit['unit_type'] == 'separator' and delimiter in vocabulary and tokens and tokens[-1] != vocabulary[delimiter]:
                model_chars = [delimiter]
            positions = list(range(len(tokens), len(tokens) + len(model_chars)))
            tokens.extend(vocabulary[c] for c in model_chars)
            mapping.append({'canonical_segment_position': offset, 'canonical_word_position': unit['canonical_position'],
                            'text': unit['text'], 'word_id': word['id'], 'unit_id': unit['id'],
                            'token_positions': positions, 'model_text': ''.join(model_chars)})
            offset += len(unit['text'])
    if ''.join(row['text'] for row in mapping) != segment['text']:
        raise ValueError('Canonical character mapping failed reconstruction')
    if tokens and delimiter in vocabulary and tokens[-1] == vocabulary[delimiter]:
        removed = len(tokens)-1; tokens.pop()
        for row in mapping: row['token_positions'] = [p for p in row['token_positions'] if p != removed]
    return tokens, mapping


def ctc_viterbi(log_probs, targets, blank):
    """Exact constrained CTC best path, including blanks and repeated targets.

    Leading/trailing blanks are excluded. Internal blank-path states belong to
    the preceding target, as in a forced-alignment trellis token self-loop.
    This derives extents from the actual constrained acoustic path; it never
    divides word intervals or interpolates missing targets.
    """
    if not targets: return []
    emissions = np.asarray(log_probs)
    if emissions.ndim != 2 or not np.all(np.isfinite(emissions)):
        raise ValueError('Invalid acoustic emissions')
    states = np.full(2*len(targets)+1, blank, dtype=int); states[1::2] = targets
    previous = np.full(len(states), -np.inf); previous[0] = 0
    back = np.zeros((len(emissions), len(states)), dtype=np.int8)
    skip = np.zeros(len(states), dtype=bool)
    skip[2:] = (states[2:] != blank) & (states[2:] != states[:-2])
    for frame, emission in enumerate(emissions):
        stay = previous
        step = np.r_[-np.inf, previous[:-1]]
        jump = np.r_[[-np.inf, -np.inf], previous[:-2]]
        jump[~skip] = -np.inf
        options = np.vstack((stay, step, jump)); choice = np.argmax(options, axis=0)
        previous = options[choice, np.arange(len(states))] + emission[states]
        back[frame] = choice
    state = len(states)-1 if previous[-1] >= previous[-2] else len(states)-2
    if not np.isfinite(previous[state]): raise ValueError('No valid CTC path')
    spans = [[] for _ in targets]; labelled = [[] for _ in targets]
    for frame in range(len(emissions)-1, -1, -1):
        if state % 2:
            spans[state//2].append(frame); labelled[state//2].append(frame)
        elif 0 < state < len(states)-1:
            spans[state//2-1].append(frame)
        state -= int(back[frame, state])
    result = []
    for target, frames, label_frames in zip(targets, spans, labelled):
        if not label_frames: raise ValueError('Incomplete CTC path')
        result.append({'first_frame': min(frames), 'last_frame': max(frames),
                       'score': float(np.exp(emissions[label_frames, target]).mean()),
                       'label_first_frame': min(label_frames), 'label_last_frame': max(label_frames),
                       'blank_path_frame_count': len(frames)-len(label_frames)})
    return result


class AlignmentProvider(Protocol):
    vocabulary: dict
    delimiter: str
    metadata: dict

    def align(self, waveform: np.ndarray, targets: list[int]) -> list[dict]: ...


class KoreanCTCProvider:
    def __init__(self, config, *, allow_download=False):
        import torch
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        self.config = config; self.torch = torch
        torch.set_num_threads(config.torch_threads); torch.manual_seed(0)
        torch.use_deterministic_algorithms(True)
        kwargs = dict(revision=config.revision, local_files_only=not allow_download)
        self.processor = Wav2Vec2Processor.from_pretrained(config.model, **kwargs)
        self.model = Wav2Vec2ForCTC.from_pretrained(config.model, **kwargs).to(config.device).eval()
        self.vocabulary = self.processor.tokenizer.get_vocab()
        self.delimiter = self.processor.tokenizer.word_delimiter_token
        self.blank = self.model.config.pad_token_id
        if self.blank is None or not any('\uac00' <= c <= '\ud7a3' or '\u1100' <= c <= '\u11ff' for c in self.vocabulary if len(c)==1):
            raise ValueError('Model dictionary has no Korean Hangul/Jamo tokens or CTC blank')
        if self.processor.feature_extractor.sampling_rate != config.sample_rate:
            raise ValueError('Model sample rate mismatch')
        stride = math.prod(self.model.config.conv_stride)
        receptive, accumulated = 1, 1
        for kernel, step in zip(self.model.config.conv_kernel, self.model.config.conv_stride):
            receptive += (kernel-1)*accumulated; accumulated *= step
        self.stride, self.receptive = stride, receptive
        self.metadata = {'provider': config.provider, 'model': config.model, 'revision': config.revision,
                         'resolved_revision': getattr(self.model.config, '_commit_hash', None),
                         'device': config.device, 'dtype': config.dtype, 'language': config.language,
                         'sample_rate': config.sample_rate, 'vocabulary_sha256': digest(self.vocabulary),
                         'vocabulary_size': len(self.vocabulary), 'blank_id': self.blank, 'delimiter': self.delimiter,
                         'token_mapping': 'direct Hangul blocks; NFD Jamo only when all constituent tokens exist; unsupported null',
                         'frame_stride_samples': stride, 'receptive_field_samples': receptive,
                         'blank_state_ownership': 'internal acoustic blank-path states assigned to preceding target; leading/trailing blanks excluded; delimiter targets retain inter-word path ownership',
                         'timestamp_convention': 'target-labelled emission receptive-field centers +/- half stride; source offset added',
                         'score_semantics': 'mean target posterior over best-path labelled frames, not calibrated boundary confidence',
                         'torch_version': torch.__version__, 'transformers_version': version('transformers')}

    def align(self, waveform, targets):
        inputs = self.processor(waveform, sampling_rate=self.config.sample_rate, return_tensors='pt')
        with self.torch.inference_mode():
            logits = self.model(**{k: v.to(self.config.device) for k,v in inputs.items()}).logits[0]
            probs = logits.log_softmax(-1).cpu().numpy()
        result = ctc_viterbi(probs, targets, self.blank)
        for row in result:
            row['start'] = max(0, (row['first_frame']*self.stride + self.receptive/2-self.stride/2)/self.config.sample_rate)
            row['end'] = min(len(waveform)/self.config.sample_rate, (row['last_frame']*self.stride+self.receptive/2+self.stride/2)/self.config.sample_rate)
        return result


def provenance(audio, timeline, config):
    software = {}
    for package in ('torch', 'transformers', 'numpy'):
        try: software[package] = version(package)
        except PackageNotFoundError: software[package] = None
    return {'audio_sha256': file_hash(audio), 'canonical_timeline_sha256': digest(base_timeline(timeline)),
            'model': config.model, 'revision': config.revision, 'config_sha256': digest(asdict(config)),
            'software': software, 'algorithm': 'canonical-ctc-viterbi-v3-blank-path-and-structural-delimiters'}


def cache_valid(cache, identity):
    return cache.get('provenance') == identity and cache.get('payload_sha256') == digest(cache.get('segments'))


def align_timeline(timeline, audio, config=None, *, provider=None, allow_download=False, cache_path=None):
    config = config or AlignmentConfig.load()
    if timeline.get('metadata', {}).get('debug_clip'): raise ValueError('Align full recording first; inherit debug units')
    before = deepcopy(timeline); result = deepcopy(timeline); identity = provenance(audio, timeline, config)
    if any(w.get('units') and any('unit_type' not in u for u in w['units']) for s in timeline['segments'] for w in s['words']):
        raise ValueError('Do not replace existing authored visual units with alignment data')
    if cache_path and Path(cache_path).exists():
        cached = json.loads(Path(cache_path).read_text(encoding='utf-8'))
        if cache_valid(cached, identity):
            if [s['id'] for s in cached['segments']] != [s['id'] for s in result['segments']]: raise ValueError('Cache segment identity mismatch')
            for segment, cached_segment in zip(result['segments'], cached['segments']):
                if [w['id'] for w in segment['words']] != [w['id'] for w in cached_segment['words']]: raise ValueError('Cache word identity mismatch')
                for word, saved in zip(segment['words'], cached_segment['words']): word['units'] = saved['units']
            result['metadata']['syllable_alignment'] = {**cached['metadata'], 'cache_reused': True}
            from backend.schemas import Timeline
            Timeline.from_dict(result); assert_invariant(before, result)
            return result, cached
        print('Alignment cache invalidated: audio/timeline/model/config/software or payload changed.', flush=True)
    provider = provider or KoreanCTCProvider(config, allow_download=allow_download)
    from backend.audio_features import load_audio
    waveform = load_audio(audio, config.sample_rate).waveform
    started = time.perf_counter(); mappings = []; failures = []
    for index, segment in enumerate(result['segments']):
        for word in segment['words']: word['units'] = unitize(word)
        targets, mapping = text_mapping(segment, provider.vocabulary, provider.delimiter)
        first = max(0, int(round((segment['start']-config.context_padding_ms/1000)*config.sample_rate)))
        last = min(len(waveform), int(round((segment['end']+config.context_padding_ms/1000)*config.sample_rate)))
        window_offset = first/config.sample_rate
        record = {'segment_id': segment['id'], 'window_start': window_offset, 'window_end': last/config.sample_rate,
                  'requested_padding_ms': config.context_padding_ms, 'mapping': mapping, 'target_ids': targets}
        mappings.append(record)
        try:
            spans = provider.align(waveform[first:last], targets) if targets else []
            if len(spans) != len(targets): raise ValueError('Provider returned incomplete token mapping')
            record['token_spans'] = spans  # Actual provider path diagnostics, including delimiter timings.
        except Exception as error:
            record['error'] = str(error); failures.append({'segment_id': segment['id'], 'error': str(error)}); spans = []
        by_unit = {r['unit_id']: r for r in mapping if r.get('unit_id')}
        for word in segment['words']:
            previous_end = None
            for unit in word['units']:
                if not unit['alignable']: continue
                positions = by_unit[unit['id']]['token_positions']
                reason = 'unsupported_dictionary' if not positions else 'chunk_alignment_failure' if not spans else None
                diagnostics = {'token_positions': positions, 'segment_id': segment['id']}
                if reason is None:
                    selected = [spans[p] for p in positions]
                    start = window_offset + min(s['start'] for s in selected)
                    end = window_offset + max(s['end'] for s in selected)
                    score = float(np.mean([s['score'] for s in selected]))
                    diagnostics.update(candidate_start=start, candidate_end=end, candidate_score=score,
                                       provider_token_spans=selected)
                    tolerance = config.boundary_tolerance_ms/1000
                    if not all(math.isfinite(v) for v in (start,end,score)) or end <= start: reason = 'invalid_interval'
                    elif previous_end is not None and start < previous_end-config.overlap_epsilon_ms/1000: reason = 'non_monotonic_or_overlap'
                    elif start < word['start']-tolerance or end > word['end']+tolerance: reason = 'outside_word_tolerance'
                    elif start < 0 or end > timeline['audio']['duration']: reason = 'outside_source'
                    elif score < config.minimum_token_posterior: reason = 'low_target_posterior'
                    else:
                        unit.update(start=start, end=end)
                        unit['alignment'].update(status='aligned', score=score)
                        previous_end = end
                unit['alignment'].update(reason=reason, diagnostics=diagnostics)
        if (index+1)%25 == 0: print(f'Aligned chunks {index+1}/{len(result["segments"])}', flush=True)
    metadata = {'provider': provider.metadata, 'config': asdict(config), 'provenance': identity,
                'runtime_seconds': time.perf_counter()-started, 'chunk_count': len(mappings), 'chunk_failures': failures,
                'cache_reused': False, 'scope': 'full_recording', 'rendering': 'data_only_word_visualization_unchanged',
                'failure_policy': 'null timestamps; no interpolation/proportional fallback',
                'non_hangul_policy': 'original graphemes retained, non-alignable; no English syllabification/numeric pronunciation expansion'}
    result['metadata']['syllable_alignment'] = metadata
    from backend.schemas import Timeline
    Timeline.from_dict(result); assert_invariant(before, result)
    cache = {'provenance': identity, 'metadata': metadata, 'mappings': mappings,
             'segments': [{'id': s['id'], 'words': [{'id': w['id'], 'units': w['units']} for w in s['words']]} for s in result['segments']]}
    cache['payload_sha256'] = digest(cache['segments'])
    return result, cache


def inherit_debug(full, debug):
    result = deepcopy(debug); offset = debug['metadata']['debug_clip']['source_start']
    lookup = {w['id']:w for s in full['segments'] for w in s['words']}
    for segment in result['segments']:
        for word in segment['words']:
            source = lookup[word['id']]
            if source['text'] != word['text'] or abs(source['start']-offset-word['start'])>1e-9 or abs(source['end']-offset-word['end'])>1e-9:
                raise ValueError('Full/debug canonical identity mismatch')
            word['units'] = deepcopy(source['units'])
            for unit in word['units']:
                if unit['start'] is not None: unit['start'] -= offset; unit['end'] -= offset
    result['metadata']['syllable_alignment'] = {**deepcopy(full['metadata']['syllable_alignment']), 'scope': 'inherited_full_recording', 'source_offset': offset}
    assert_invariant(debug, result)
    from backend.schemas import Timeline
    Timeline.from_dict(result)
    return result
