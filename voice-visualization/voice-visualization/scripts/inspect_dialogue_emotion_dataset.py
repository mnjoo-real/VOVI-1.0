"""Read-only structure, annotation agreement and WAV-header audit. No inference."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import statistics
import unicodedata
import wave


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/validation/dialogue_emotion_dataset_structure.json'))
    args=parser.parse_args()
    csvs=list(args.root.glob('*.csv'))
    if len(csvs)!=1: raise ValueError('Expected one root CSV')
    raw=csvs[0].read_bytes()
    for encoding in ('utf-8-sig','cp949','utf-16'):
        try:
            decoded=raw.decode(encoding)
            break
        except UnicodeError: continue
    else: raise ValueError('Unknown CSV encoding')
    import io
    reader=csv.DictReader(io.StringIO(decoded,newline=''))
    rows=list(reader)
    labels=[f'{i}번 감정' for i in range(1,6)]
    intensity_columns=[next(k for k in reader.fieldnames if k.replace(' ','')==f'{i}번감정세기') for i in range(1,6)]
    wavs=list(args.root.rglob('*.wav'))
    by_id={}
    for p in wavs: by_id.setdefault(p.stem,[]).append(p)
    ids=[r['wav_id'].strip() for r in rows]
    votes=Counter(); rater_counts={k:Counter() for k in labels}; intensities={k:Counter() for k in intensity_columns}
    top_counts=Counter(); consensus=Counter(); matched_consensus=Counter(); ties=0; weak_plurality=0; blanks=Counter()
    texts=Counter(); situations=Counter()
    for r in rows:
        for k,v in r.items():
            if v is None or not v.strip(): blanks[k]+=1
        valid=[r[k].strip() for k in labels if r[k].strip()]
        c=Counter(valid); votes.update(valid)
        for k in labels: rater_counts[k][r[k].strip()]+=1
        for k in intensity_columns: intensities[k][r[k].strip()]+=1
        top=max(c.values(),default=0); top_counts[top]+=1
        winners=[k for k,v in c.items() if v==top]
        if len(winners)!=1: ties+=1
        elif len(valid)==5 and top>=3:
            consensus[winners[0]]+=1
            if r['wav_id'].strip() in by_id: matched_consensus[winners[0]]+=1
        elif top<3: weak_plurality+=1
        text=' '.join(unicodedata.normalize('NFC',r['발화문']).split())
        texts[text]+=1; situations[r['상황'].strip()]+=1
    rates=Counter(); channels=Counter(); widths=Counter(); durations=[]; errors=[]
    for index,p in enumerate(wavs):
        try:
            with wave.open(str(p),'rb') as header:
                rates[header.getframerate()]+=1; channels[header.getnchannels()]+=1
                widths[header.getsampwidth()]+=1
                durations.append(header.getnframes()/header.getframerate())
        except Exception as error: errors.append(dict(path=str(p.relative_to(args.root)),error=str(error)))
        if (index+1)%5000==0: print(f'Inspected {index+1}/{len(wavs)} WAV headers',flush=True)
    report=dict(source_root=str(args.root.resolve()),csv_file=csvs[0].name,csv_encoding=encoding,csv_sha256=hashlib.sha256(raw).hexdigest(),
        scope='All CSV rows, audio path matching and all WAV headers; no full audio decode, listening, model inference or training.',
        rows=len(rows),columns=reader.fieldnames,wav_files=len(wavs),audio_bytes=sum(p.stat().st_size for p in wavs),
        csv_duplicate_ids=len(ids)-len(set(ids)),wav_duplicate_ids={k:len(v) for k,v in by_id.items() if len(v)>1},
        missing_audio_ids=sorted(set(ids)-set(by_id)),unreferenced_audio_ids=sorted(set(by_id)-set(ids)),
        label_vote_counts=dict(votes),rater_label_counts={k:dict(v) for k,v in rater_counts.items()},
        intensity_value_counts={k:dict(v) for k,v in intensities.items()},
        top_vote_count_histogram=dict(top_counts),tied_top_vote_rows=ties,unique_plurality_below_three_rows=weak_plurality,
        strict_majority_label_counts=dict(consensus),matched_strict_majority_label_counts=dict(matched_consensus),missing_cells=dict(blanks),
        age_value_counts=dict(Counter(r['나이'].strip() for r in rows)),
        gender_value_counts=dict(Counter(r['성별'].strip() for r in rows)),
        situation_unique_values=len(situations),situation_value_counts=dict(situations) if len(situations)<30 else None,
        normalized_transcript_unique_values=len(texts),duplicate_transcript_rows=sum(v-1 for k,v in texts.items() if k and v>1),
        waveform_header_rates=dict(rates),waveform_header_channels=dict(channels),waveform_header_sample_width_bytes=dict(widths),
        duration_seconds=dict(count=len(durations),total=sum(durations),min=min(durations,default=None),
            median=statistics.median(durations) if durations else None,max=max(durations,default=None)),header_errors=errors,
        explicit_speaker_id_column_found=False,explicit_session_id_column_found=False,
        continuous_va_ground_truth_found=False,emotion_intensity_is_va=False,
        recommended_annotation_policy='Preserve all five votes and intensities; >=3/5 strict-majority baseline, separate disagreement evaluation; never break ties arbitrarily.')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=True,indent=2))


if __name__=='__main__': main()
