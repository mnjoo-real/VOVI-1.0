"""Read-only TAR inventory and sampled WAV headers; no extraction or training."""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import tarfile
import wave


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,default=Path('data/validation/small_emotion_dataset_structure.json'))
    args=parser.parse_args()
    paths=sorted(args.root.rglob('*.tar'))
    records=[]; extensions=Counter(); groups=Counter(); samples=[]; errors=[]
    for index,path in enumerate(paths):
        try:
            with tarfile.open(path,'r:') as archive:
                members=[m for m in archive.getmembers() if m.isfile()]
                counts=Counter(Path(m.name).suffix.lower() for m in members)
                extensions.update(counts)
                wavs=[m for m in members if Path(m.name).suffix.lower()=='.wav']
                ids=[Path(m.name).stem for m in wavs]
                numbers=[]; naming_errors=0
                for member in wavs:
                    match=re.fullmatch(re.escape(path.stem)+r'_(\d{6})',Path(member.name).stem)
                    if match: numbers.append(int(match.group(1)))
                    else: naming_errors+=1
                record=dict(archive=str(path.relative_to(args.root)),archive_id=path.stem,
                    bytes=path.stat().st_size,files=len(members),extensions=dict(counts),
                    duplicate_names=len(ids)-len(set(ids)),naming_errors=naming_errors,
                    utterance_indices=sorted(numbers),
                    non_audio_members=[m.name for m in members if Path(m.name).suffix.lower()!='.wav'])
                records.append(record)
                groups[path.stem[:2]]+=1  # ID prefix only; sex/age semantics not verified.
                for offset in sorted({0,len(wavs)//2,len(wavs)-1}) if wavs else []:
                    member=wavs[offset]
                    try:
                        with archive.extractfile(member) as stream, wave.open(stream,'rb') as header:
                            samples.append(dict(archive=record['archive'],member=member.name,
                                rate=header.getframerate(),channels=header.getnchannels(),
                                sample_width_bytes=header.getsampwidth(),frames=header.getnframes(),
                                seconds=header.getnframes()/header.getframerate(),compression=header.getcomptype()))
                    except Exception as error:
                        errors.append(dict(archive=record['archive'],member=member.name,error=str(error)))
            if (index+1)%100==0: print(f'Inspected {index+1}/{len(paths)} archives',flush=True)
        except Exception as error:
            errors.append(dict(archive=str(path.relative_to(args.root)),error=str(error)))
    report=dict(root=str(args.root.resolve()),scope='All TAR member inventories; up to three WAV headers per archive. No full audio decode, content hashes or emotion inference.',
        archives_found=len(paths),archives_indexed=len(records),total_archive_bytes=sum(p.stat().st_size for p in paths),
        member_extensions=dict(extensions),archive_id_prefix_counts=dict(groups),
        wav_count_distribution=dict(Counter(r['extensions'].get('.wav',0) for r in records)),
        identical_utterance_index_sets=bool(records) and all(r['utterance_indices']==records[0]['utterance_indices'] for r in records),
        sampled_rates=dict(Counter(x['rate'] for x in samples)),sampled_channels=dict(Counter(x['channels'] for x in samples)),
        sampled_widths=dict(Counter(x['sample_width_bytes'] for x in samples)),
        sampled_duration_seconds=dict(min=min((x['seconds'] for x in samples),default=None),max=max((x['seconds'] for x in samples),default=None)),
        emotion_labels_verified=False,continuous_va_ground_truth_found=False,errors=errors,archives=records,wav_header_samples=samples)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('archives','wav_header_samples')},ensure_ascii=True,indent=2))


if __name__=='__main__': main()
