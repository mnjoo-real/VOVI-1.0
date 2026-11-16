import unittest
import csv
import tempfile
from pathlib import Path
from annotations import summarize_votes,composition_report,load_annotations


class AnnotationTests(unittest.TestCase):
    def test_explicit_year_is_scoped_and_lowercase_votes_keep_originals(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            fields=['wav_id']+[f'{i}번감정' for i in range(1,6)]+[f'{i}번감정세기' for i in range(1,6)]
            for year in ('year1','year2'):
                with (root/(year+'.csv')).open('w',encoding='cp949',newline='') as stream:
                    writer=csv.DictWriter(stream,fieldnames=fields); writer.writeheader()
                    writer.writerow(dict(wav_id='shared',**{f'{i}번감정':'angry' for i in range(1,6)},
                                         **{f'{i}번감정세기':1 for i in range(1,6)}))
                nested=root/year/'nested'; nested.mkdir(parents=True)
                (nested/'shared.wav').write_bytes(b'audio')
            rows,source=load_annotations(root,'year2.csv')
            self.assertEqual(source['wav_files'],1)
            self.assertEqual(rows[0]['audio_path'],'year2/nested/shared.wav')
            self.assertEqual(rows[0]['raw_votes'],['angry']*5)
            self.assertEqual(rows[0]['votes'],['Angry']*5)
            with self.assertRaises(ValueError): load_annotations(root)

    def test_unanimous_vs_neutral_mix_preserve_support_and_rated_intensity_separately(self):
        strong=summarize_votes(['Angry']*5,[1]*5)
        mixed=summarize_votes(['Angry']*3+['Neutral']*2,[2]*3+[0]*2)
        self.assertEqual(strong['group'],'nonneutral_unanimous')
        self.assertEqual(mixed['group'],'one_nonneutral_plus_neutral')
        self.assertEqual(strong['majority_label'],mixed['majority_label'])
        self.assertEqual(strong['vote_fractions']['Angry'],1)
        self.assertEqual(mixed['vote_fractions']['Angry'],.6)
        self.assertLess(strong['intensity_mean_all_raters'],mixed['intensity_mean_all_raters'])

    def test_multiple_non_neutral_ties_are_not_collapsed(self):
        row=summarize_votes(['Angry','Angry','Sadness','Sadness','Neutral'],[1,1,1,1,0])
        self.assertEqual(row['group'],'multiple_nonneutral_plus_neutral')
        self.assertTrue(row['top_vote_tied_among_nonneutral'])
        self.assertIsNone(row['majority_label'])
        self.assertEqual(row['nonneutral_distinct'],2)

    def test_five_groups_partition_records_and_low_single_emotion_support_can_be_neutral_majority(self):
        votes=[['Neutral']*5,['Angry']*5,['Angry']+['Neutral']*4,
            ['Angry','Sadness']+['Neutral']*3,['Angry']*3+['Sadness']*2]
        rows=[summarize_votes(v,[0 if x=='Neutral' else 1 for x in v]) for v in votes]
        report=composition_report(rows)
        self.assertTrue(all(x['count']==1 for x in report['groups'].values()))
        self.assertEqual(rows[2]['majority_label'],'Neutral')
        self.assertEqual(report['multiple_nonneutral_total']['count'],2)


if __name__=='__main__': unittest.main()
