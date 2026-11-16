"""The eighteen frozen-head experiments and their saved prediction contracts."""
from pathlib import Path

ROOT=Path(__file__).resolve().parent
LABELS=['happiness','angry','disgust','fear','neutral','sadness','surprise']
DEFINITIONS={
 'D0':('전체 soft label','전체 성공 음성',30805),
 'D1U':('만장일치·비균형','7감정 만장일치; 균형 가중치 없음',9617),
 'D1B':('만장일치·균형','7감정 만장일치; 주감정별 균형 가중치',9617),
 'D2':('4명 이상·복합 비중립 제외','만장일치 + 비중립 종류 하나 이하의 4:1; 중립4 조합 포함',13346),
 'D3':('4명 이상·복합 비중립 포함','만장일치 + 모든 4:1 조합',17515),
 'D4':('중립4 조합 추가 제외','중립5·비중립5 만장일치 + 비중립4/중립1',12199)}


def catalog():
    base=ROOT/'results/embedding-7emotion-2026-10-15'
    rows=[]
    for ds in DEFINITIONS:
        for mode in ['VA-only','Embedding','VA+Embedding']:
            if ds=='D0':
                if mode=='VA-only':
                    directory=ROOT/'results/soft-label-va-2026-10-15'
                    ck=directory/'mlp16.pt';pred=directory/'test_predictions.csv'
                else:
                    directory=base/'heads';stem='embedding' if mode=='Embedding' else 'embedding_va'
                    ck=directory/(stem+'_mlp64.pt');pred=directory/(stem+'_test_predictions.csv')
                prefix='pred_'
            elif mode!='Embedding':
                stem='va_only' if mode=='VA-only' else 'embedding_va'
                directory=ROOT/'results/remaining-feature-modes-2026-10-21'/(ds+'_'+stem)
                ck=directory/'head.pt';pred=directory/'test_predictions.csv';prefix='pred_'
            else:
                folder,stem={'D1U':('unanimous-balanced-2026-10-21','unanimous_unweighted'),
                             'D1B':('unanimous-balanced-2026-10-21','unanimous_balanced'),
                             'D2':('four-vote-balanced-2026-10-21','exclude_mixed'),
                             'D3':('four-vote-balanced-2026-10-21','include_mixed'),
                             'D4':('neutral-minority-balanced-2026-10-21','neutral_minority_only')}[ds]
                directory=ROOT/'results'/folder;ck=directory/(stem+'.pt');pred=directory/'test_predictions.csv';prefix=stem+'_'
            ident=ds+'_'+{'VA-only':'va_only','Embedding':'embedding','VA+Embedding':'embedding_va'}[mode]
            rows.append(dict(id=ident,dataset=ds,mode=mode,checkpoint=ck,predictions=pred,prefix=prefix))
    return rows
