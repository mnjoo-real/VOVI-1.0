"""Prepare a blinded, train-only human audio/emoji suitability pilot."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import shutil

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parent
SEED=20261015
LABELS=['happiness','angry','disgust','fear','neutral','sadness','surprise']
YEARS=['4차년도','5차년도','5차년도_2차']


def sha(data): return hashlib.sha256(data).hexdigest()
def save(path,value): path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def diverse_sample(pool,n):
    """Greedy marginal coverage; descriptive pilot quotas, not power analysis."""
    if len(pool)<n: raise ValueError('Insufficient candidates for a declared sampling cell')
    ordered=sorted(pool,key=lambda r:sha(f"{SEED}:{r['audio_sha256']}".encode()))
    import numpy as np
    bins={}
    for axis in ['valence','arousal','duration_seconds']:
        values=[r[axis] for r in ordered]
        edges=np.quantile(values,[1/3,2/3])
        bins[axis]={r['audio_sha256']:int(np.searchsorted(edges,r[axis],side='right')) for r in ordered}
    counts=Counter(); chosen=[]
    def tags(r):
        return [('support',r['top_votes']),('intensity',int(r['matching_intensity']>=1.5)),
                *[(k,bins[k][r['audio_sha256']]) for k in bins]]
    while len(chosen)<n:
        pick=max(ordered,key=lambda r:sum(1/(1+counts[t]) for t in tags(r)))
        chosen.append(pick); ordered.remove(pick); counts.update(tags(pick))
    return chosen


def make_batches(item_ids):
    rng=random.Random(SEED); order=list(item_ids); rng.shuffle(order)
    batches=[]
    # 84 x 5 = 420 primary tasks: 21 disjoint-within-batch lists of 20.
    for i in range(21):
        ids=(order*5)[i*20:(i+1)*20]
        rng.shuffle(ids)
        tasks=[dict(trial_id=f'b{i+1:02d}-t{j+1:02d}',item_id=eid,is_repeat=False) for j,eid in enumerate(ids)]
        for position,source in [(10,1),(21,6)]:
            original=tasks[source]
            tasks.insert(position,dict(trial_id=f'b{i+1:02d}-r{source}',item_id=original['item_id'],
                                      is_repeat=True,repeat_of=original['trial_id']))
        opaque={t['trial_id']:sha(f"{SEED}:{t['trial_id']}".encode())[:16] for t in tasks}
        for t in tasks:
            if 'repeat_of' in t: t['repeat_of']=opaque[t['repeat_of']]
            t['trial_id']=opaque[t['trial_id']]
        batches.append(dict(id=f'B{i+1:02d}',trials=tasks))
    assert all(len({t['item_id'] for t in b['trials'] if not t['is_repeat']})==20 for b in batches)
    assert set(Counter(t['item_id'] for b in batches for t in b['trials'] if not t['is_repeat']).values())=={5}
    return batches


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset',type=Path,default=REPO.parents[1]/'emotion-dataset')
    parser.add_argument('--output',type=Path,default=ROOT/'results/audio-emoji-suitability-2026-10-15')
    args=parser.parse_args(); output=args.output
    if output.exists(): raise FileExistsError('Study already exists; preserve the study/version and responses')
    splitpath=ROOT/'results/soft-label-va-2026-10-15/split_manifest.jsonl'
    split=[json.loads(line) for line in splitpath.read_text(encoding='utf-8').splitlines()]
    allowed={(r['dataset'],r['wav_id']):r for r in split if r['split']=='train'}
    candidates=[]; source_hashes={}
    for year in YEARS:
        path=ROOT/'results/va-g4'/year/'va_records.jsonl'; source_hashes[year]=sha(path.read_bytes())
        for line in path.read_text(encoding='utf-8').splitlines():
            r=json.loads(line); key=(year,r['wav_id'])
            if key not in allowed or r['prediction']['status']!='ok': continue
            frozen=allowed[key]; prediction=r['prediction']
            assert prediction['audio_sha256']==frozen['audio_sha256'] and r['votes']==frozen['votes']
            majority=frozen['majority_label']
            intensity=r['intensity_mean_by_label'].get(majority,r['intensity_mean_all_raters'])
            candidates.append(dict(**frozen,valence=prediction['valence'],arousal=prediction['arousal'],
                duration_seconds=prediction['duration_seconds'],matching_intensity=intensity))
    selected=[]
    for label in LABELS:
        for year,n in zip(YEARS,[3,3,4]):
            selected+=diverse_sample([r for r in candidates if r['dataset']==year and r['majority_label']==label],n)
    for year,n in zip(YEARS,[5,5,4]):
        selected+=diverse_sample([r for r in candidates if r['dataset']==year and r['majority_label'] is None],n)
    assert len(selected)==84 and len({r['audio_sha256'] for r in selected})==84
    rng=random.Random(SEED); rng.shuffle(selected)
    structurepath=REPO/'config/emoji-structure.json'; structure=json.loads(structurepath.read_text(encoding='utf-8'))
    assert len(structure['items'])==8
    for i,r in enumerate(selected,1): r['item_id']=f'E{i:03d}'
    identity=dict(seed=SEED,split_manifest_sha256=sha(splitpath.read_bytes()),structure_sha256=sha(structurepath.read_bytes()),
        selected_audio_sha256=[r['audio_sha256'] for r in selected],schema_version=1,
        condition='audio_only_usual_hearing_devices_allowed',groups=['general','dhh'])
    study_id=sha(json.dumps(identity,sort_keys=True).encode())[:20]
    audio_index={}
    for year in YEARS:
        for p in (args.dataset/year).rglob('*.wav'):
            key=(year,p.stem)
            if key in audio_index: raise ValueError('Duplicate audio ID')
            audio_index[key]=p
    # Verify every selected original before creating the study.
    for r in selected:
        p=audio_index[(r['dataset'],r['wav_id'])]
        assert sha(p.read_bytes())==r['audio_sha256']
    public=output/'public'; (public/'audio').mkdir(parents=True); (public/'assets').mkdir()
    for r in selected: shutil.copyfile(audio_index[(r['dataset'],r['wav_id'])],public/'audio'/(r['item_id']+'.wav'))
    stimuli=[]
    for item in structure['items']:
        name=item['asset_url'].rsplit('/',1)[-1]
        shutil.copyfile(REPO/'frontend/assets/twemoji-14.0.2'/name,public/'assets'/name)
        stimuli.append(dict(id=item['id'],glyph=item['glyph'],asset='assets/'+name))
    for name in ['LICENSE-GRAPHICS','ATTRIBUTION.md']:
        shutil.copyfile(REPO/'frontend/assets/twemoji-14.0.2'/name,public/'assets'/name)
    for name in ['index.html','study.js','study.css']:
        shutil.copyfile(ROOT/'audio_emoji_ui'/name,public/name)
    batches=make_batches([r['item_id'] for r in selected])
    # Repeat status and sampling labels stay outside the public web root.
    public_batches=[dict(id=b['id'],trials=[dict(trial_id=t['trial_id'],item_id=t['item_id']) for t in b['trials']]) for b in batches]
    study=dict(study_id=study_id,schema_version=1,condition=identity['condition'],
        groups=[dict(id='general',label='일반 청취 집단'),dict(id='dhh',label='DHH 집단')],
        emojis=stimuli,items=[dict(id=r['item_id'],audio='audio/'+r['item_id']+'.wav') for r in selected],batches=public_batches)
    save(public/'study.json',study)
    protocol=dict(**identity,study_id=study_id,status='prepared_no_human_responses',source_sha256=source_hashes,
        n_items=84,n_majority_per_label=10,n_no_majority=14,
        n_batches_per_group=21,n_primary_per_batch=20,n_repeats_per_batch=2,
        target_independent_raters_per_item_per_group=5,target_groups=2,
        primary_judgments_target=840,total_trials_with_repeats_target=924,
        participant_plan='At least 21 distinct participant codes per group; one assigned batch per person. Codes alone do not verify real-world identities.',
        evaluation='Rate each of 8 emojis 0..3, then pick best emoji or none. Unable-to-evaluate is a separate state, not none or neutral.',
        target_policy='Group-separated 9-choice distributions include none; ordinal ratings retained separately. No automatic merging of groups, no none-to-neutral replacement.',
        sampling='Train only. Per majority label, year quotas 3/3/4; ambiguous year quotas 5/5/4. Greedy coverage of vote count, separate rated intensity, within-cell V/A and duration tertiles.',
        purpose='Feasibility and suitability pilot; 84 selected recordings are not a representative prevalence estimate or a sufficient final emoji benchmark.',
        privacy='Participant supplies a researcher-issued pseudonym; no name, hearing diagnosis or contact data requested.',
        access='Local supervised collection; static page stores responses in this browser and exports JSON. No server-side automatic collection or public deployment.',
        actual_human_ratings=0)
    save(output/'protocol.json',protocol); save(output/'assignment_key.json',batches)
    (output/'research_manifest.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
    save(output/'sampling_summary.json',dict(by_year=dict(Counter(r['dataset'] for r in selected)),
        by_majority=dict(Counter(r['majority_label'] or 'no_majority' for r in selected)),
        by_votes=dict(Counter(str(r['top_votes']) for r in selected)),
        total_primary_audio_seconds=sum(r['duration_seconds'] for r in selected)))
    (output/'responses').mkdir()
    (output/'README.md').write_text('# 음성–8이모지 적합도 pilot\n\n'
        '준비 완료. 실제 사람 응답은 아직 0개다. 두 집단을 별도로 수집한다.\n\n'
        '일반 청취 집단과 DHH 집단 모두 음성만 제시하고 평소 보조기기 사용을 허용한다. '
        '청취 불가·판단 불가는 별도 기록하며 적합 없음·중립으로 치환하지 않는다.\n\n'
        '84개 음성: 7감정 다수결별 10개씩 70개와 다수결 없는 14개. 전부 기존 train에서만 추출했다. '
        '그룹마다 음성당 서로 다른 5명 목표이며, 21개 batch × 20개 본 문항 + 2개 반복 문항이다. '
        '최소 21명씩 두 집단 42명이 한 batch씩 평가하면 본 문항 840개, 반복 포함 924개다. '
        '이는 pilot 운영 기본값이며 통계적 검정력 산정 결과가 아니다.\n\n'
        '## 실행\n\n저장소 루트에서 다음을 실행하고 http://127.0.0.1:8010 을 연다.\n\n'
        '```powershell\n.venv/Scripts/python.exe -m http.server 8010 --bind 127.0.0.1 --directory "fine tuning/results/audio-emoji-suitability-2026-10-15/public"\n```\n\n'
        '연구자가 참여자별 중복 없는 코드와 해당 집단의 B01–B21 중 한 batch를 배정한다. '
        '같은 사람이 여러 batch 또는 두 집단에 중복 참여하지 않도록 배정표를 관리한다. '
        '브라우저 자동 저장은 서버 수집이 아니므로, 종료 시 JSON을 내려받아 연구자가 responses/에 모아야 한다. '
        '수집 파일에는 참여자 코드가 있으므로 공개하지 않는다.\n\n'
        '각 음성을 끝까지 들은 뒤 8개 각각의 적합도(0 전혀 맞지 않음–3 매우 잘 맞음)와 '
        '최적 선택을 기록한다. 모두 0인 경우 적합 없음, 청취/판단 불가이면 별도 건너뛰기 사유를 선택한다. '
        '재생 조건과 시간은 브라우저 자기보고형 기록이며 실제 청취나 평가자 신원을 증명하지 않는다.\n\n'
        '평가자에게는 기존 감정표·세기·VA·모델 예측·선정 층·반복 여부를 보여주지 않는다. '
        '두 집단의 수집 결과를 별도로 분석하고 DHH 참여자의 평가 불가율도 보고한다. '
        '이 pilot는 이미 탐색한 자료의 train 일부이므로 외부 검증이나 DHH 사용성 검증 완료가 아니다.\n\n'
        'protocol.json과 research_manifest.jsonl은 연구자용이다. 웹 서버는 public/만 제공한다. '
        '검증·집계는 fine tuning/collect_audio_emoji_ratings.py를 사용한다.\n',encoding='utf-8')
    print(json.dumps(dict(study_id=study_id,n_items=84,human_responses=0,output=str(output)),ensure_ascii=True))


if __name__=='__main__': main()
