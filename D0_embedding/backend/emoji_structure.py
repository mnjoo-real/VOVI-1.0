"""Survey-confirmed assets, separate from uncalibrated recognition probabilities."""
import json
import math
from pathlib import Path

STRUCTURE = json.loads((Path(__file__).resolve().parents[1]/'config/emoji-structure.json').read_text(encoding='utf-8'))
ITEMS = {x['id']:x for x in STRUCTURE['items']}
LABEL_MAPPING = dict(happy='grinning_smiling_eyes',sad='crying',angry='angry',neutral='neutral')
SER_POLICY = json.loads((Path(__file__).resolve().parents[1]/'config/ser-emoji-mapping.json').read_text(encoding='utf-8'))


def presentation(result):
    """Re-map stored four-class outputs; stale glyphs never determine presentation."""
    if result.get('status') != 'accepted':
        return dict(status='suppressed',id=None,reason=result.get('reason',result.get('status','missing')))
    # Role predictions must come from the explicit eight-score decision path.
    if result.get('label_space') == SER_POLICY['label_space']:
        eid = SER_POLICY['mapping'].get(result.get('label'))
        policy = SER_POLICY['status']
    elif result.get('label_space') == 'vovi-eight-roles':
        eid = result.get('label')
        policy = 'eight_role_classifier'
    elif result.get('label_space') == 'vovi-six-roles':
        return dict(status='suppressed',id=None,reason='superseded_label_space')
    else:
        eid = LABEL_MAPPING.get(result.get('label'))
        policy = 'provisional_four_class_display_mapping'
    display_items = SER_POLICY['items'] if result.get('label_space') == SER_POLICY['label_space'] else ITEMS
    if eid not in display_items:
        return dict(status='suppressed',id=None,reason='unsupported_label')
    item = display_items[eid]
    return dict(status='selected',id=eid,glyph=item['glyph'],role=item['role'],
        asset='assets/twemoji-14.0.2/'+item['asset_url'].rsplit('/',1)[-1],
        structure_version=STRUCTURE['confirmed_date'],asset_version=STRUCTURE['asset_version'],
        mapping_policy=policy,survey_coordinates_used_for_classification=False,
        human_suitability_validated=False)


def attach_presentation(result):
    selected = presentation(result)
    return {**result,'emoji':selected.get('glyph'),'emoji_id':selected['id'],'emoji_selection':selected}


def eight_role_decision(scores, config, *, provider):
    """Adapter for a genuine eight-role classifier; it does not manufacture scores.

    A provider must supply normalized scores for these eight role IDs. Training and
    validation are the provider's responsibility; this adapter is not a model.
    """
    if not isinstance(provider,str) or not provider.strip():
        raise ValueError('Eight-role scores require provider provenance')
    if set(scores) != set(ITEMS):
        raise ValueError('Eight-role scores must cover the exact confirmed role IDs')
    values = {k:float(v) for k,v in scores.items()}
    if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()) or not math.isclose(sum(values.values()),1.,abs_tol=1e-5):
        raise ValueError('Eight-role scores must be normalized finite probabilities')
    ranking = sorted(values,key=values.get,reverse=True)
    label = ranking[0]; confidence = values[label]; margin = confidence-values[ranking[1]]
    accepted = confidence >= config.minimum_confidence and margin >= config.minimum_margin
    return attach_presentation(dict(status='accepted' if accepted else 'uncertain',
        label=label if accepted else None,candidate_label=label,scores=values,
        confidence=confidence,margin=margin,label_space='vovi-eight-roles',provider=provider,
        confidence_semantics='uncalibrated model softmax'))
