import csv
import json
from pathlib import Path

repo = Path(__file__).resolve().parents[1]
plan = json.loads((repo / 'data/validation/emotion_dataset_second_round_move_plan.json').read_text(encoding='utf-8-sig'))
root = Path(plan['dataset_root'])
destination = Path(plan['moves'][0]['destination']).parent
label_csv = root / (destination.name + '.csv')
with label_csv.open(encoding='cp949', newline='') as stream:
    expected = {row['wav_id'].removesuffix('.wav') for row in csv.DictReader(stream)}
actual = {p.stem for p in destination.glob('*.wav')}
wrong_sizes = [Path(item['destination']).name for item in plan['moves']
               if not Path(item['destination']).is_file()
               or Path(item['destination']).stat().st_size != item['bytes']]
report = {
    'destination': str(destination),
    'csv_ids': len(expected),
    'destination_wavs': len(actual),
    'missing_ids': sorted(expected - actual),
    'unexpected_ids': sorted(actual - expected),
    'size_mismatches': wrong_sizes,
    'remaining_root_wavs': len(list(root.glob('*.wav'))),
}
report['passed'] = not any((report['missing_ids'], report['unexpected_ids'], wrong_sizes, report['remaining_root_wavs']))
output = repo / 'data/validation/emotion_dataset_second_round_move_verification.json'
output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=True, indent=2))
if not report['passed']:
    raise SystemExit(1)
