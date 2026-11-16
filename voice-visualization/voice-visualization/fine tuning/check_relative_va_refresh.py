"""Reproducible synthetic dynamics check, NOT an accuracy or listening study."""
from dataclasses import asdict
from pathlib import Path
import json
import math

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from relative_va_refresh import RelativeVARefresh, SPACE, ROOT, replay


def main():
    output = ROOT/'fine tuning/results/relative-refresh'
    output.mkdir(parents=True, exist_ok=True)
    controller = RelativeVARefresh()
    p = controller.centers
    interpolate = lambda a, b, fraction: tuple(x+(y-x)*fraction for x, y in zip(a, b))
    scenarios = {
        'boundary_jitter': [p['grinning_smiling_eyes']]*20 + [interpolate(p['grinning_smiling_eyes'], p['heart_eyes'], .49 if i%2 else .51) for i in range(80)],
        'gradual_change': [p['grinning_smiling_eyes']]*20 + [interpolate(p['grinning_smiling_eyes'], p['heart_eyes'], i/100) for i in range(1, 101)] + [p['heart_eyes']]*20,
        'single_spike': [p['neutral']]*20 + [p['angry']] + [p['neutral']]*30,
        'sustained_step_and_return': [p['neutral']]*20 + [p['angry']]*30 + [p['neutral']]*30,
        'already_angry_at_start': [p['angry']]*40,
    }
    expected = {'boundary_jitter': ('grinning_smiling_eyes', 0), 'gradual_change': ('heart_eyes', 1),
                'single_spike': ('neutral', 0), 'sustained_step_and_return': ('neutral', 2),
                'already_angry_at_start': ('angry', 0)}
    summary = {'evidence': 'SYNTHETIC ENGINEERING CHECK ONLY; not temporal emotion accuracy',
               'config': asdict(controller.config), 'coordinate_space': SPACE,
               'survey_sha256': controller.structure_sha256, 'scenarios': {}}
    fig, axes = plt.subplots(len(scenarios), 1, figsize=(13, 12))
    role_order = list(p)
    for ax, (name, points) in zip(axes, scenarios.items()):
        observations = [dict(timestamp_seconds=i*.1, session_id=name, speaker_id='synthetic-speaker',
                             provider='synthetic-fixture', calibration_id='synthetic-survey-space-identity',
                             coordinate_space=SPACE, reliable=True, valence=point[0], arousal=point[1])
                        for i, point in enumerate(points)]
        source = output/(name+'.input.jsonl')
        source.write_text(''.join(json.dumps(o)+'\n' for o in observations), encoding='utf-8')
        decisions = replay(source, output/(name+'.decisions.jsonl'))
        nearest = [min(p, key=lambda k: math.dist(point, p[k])) for point in points]
        # Fair comparison: initialize all geometric methods from the first point.
        # Then compare an adjacent-frame delta gate (fixed 0.05 in survey units).
        delta_only, current = [], nearest[0]
        for i, point in enumerate(points):
            if i and math.dist(point, points[i-1]) >= .05:
                current = nearest[i]
            delta_only.append(current)
        count_changes = lambda values: sum(a != b for a, b in zip(values, values[1:]))
        hybrid = [d['emoji_id'] for d in decisions]
        switches = [d for d in decisions if d['refreshed'] and d['reason'] != 'initialized']
        final, changes = expected[name]
        assert hybrid[-1] == final and len(switches) == changes, name
        summary['scenarios'][name] = {
            'observations': len(points), 'nearest_switches_excluding_initial': count_changes(nearest),
            'adjacent_delta_switches': count_changes(delta_only), 'adjacent_delta_final': delta_only[-1],
            'hybrid_switches_excluding_initialization': len(switches), 'hybrid_final': hybrid[-1],
            'hybrid_change_times': [d['timestamp_seconds'] for d in switches],
            'synthetic_expectation_passed': True,
        }
        for label, values, style in [('nearest', nearest, '--'), ('adjacent delta gate', delta_only, ':'),
                                     ('anchored hybrid', hybrid, '-')]:
            ax.step([o['timestamp_seconds'] for o in observations], [role_order.index(x) for x in values],
                    where='post', label=label, linestyle=style, alpha=.85)
        ax.set(title=name.replace('_', ' '), yticks=range(len(role_order)), yticklabels=role_order,
               xlabel='Synthetic source time (seconds)')
        ax.grid(alpha=.2)
    axes[0].legend(loc='upper right')
    fig.suptitle('Synthetic geometry/dynamics checks — not speech or perceptual validation')
    fig.tight_layout(); fig.savefig(output/'synthetic_refresh_comparison.png', dpi=130); plt.close(fig)
    (output/'engineering_check.json').write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')
    (output/'provisional_config.json').write_text(json.dumps(asdict(controller.config), indent=2)+'\n', encoding='utf-8')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
