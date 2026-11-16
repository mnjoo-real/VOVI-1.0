"""Check preservation of disagreement, tie semantics and split leakage guards."""
import unittest
import numpy as np
import torch
from train_va_soft_labels import assign_splits, soft_ce, hard_metrics


class SoftLabelTests(unittest.TestCase):
    def test_soft_loss_retains_minority_vote(self):
        q=torch.tensor([[.6,.4,0.,0.,0.,0.,0.]])
        logits=torch.tensor([[2.,1.,0.,0.,0.,0.,0.]],requires_grad=True)
        loss=soft_ce(logits,q)
        expected=-(.6*torch.log_softmax(logits,1)[0,0]+.4*torch.log_softmax(logits,1)[0,1])
        self.assertAlmostEqual(float(loss.detach()),float(expected.detach()))
        loss.backward()
        self.assertTrue(torch.allclose(logits.grad,torch.softmax(logits.detach(),1)-q))

    def test_split_is_stable_and_audio_disjoint(self):
        records=[dict(dataset='year',stratum_label='tie',audio_sha256=str(i)) for i in range(100)]
        a=assign_splits(records); b=assign_splits(list(reversed(records)))
        self.assertEqual(dict(zip([r['audio_sha256'] for r in records],a)),
                         dict(zip([r['audio_sha256'] for r in reversed(records)],b)))
        self.assertEqual({k:int((a==k).sum()) for k in ['train','dev','test']},dict(train=70,dev=15,test=15))
        with self.assertRaises(ValueError):
            assign_splits(records+[records[0]])

    def test_tie_and_plurality_are_excluded_from_hard_metrics(self):
        rows=[dict(majority_label=None),dict(majority_label=None),dict(majority_label='angry')]
        prediction=np.eye(7)[[0,0,1]]
        metrics,cm=hard_metrics(rows,prediction)
        self.assertEqual(metrics['n'],1)
        self.assertEqual(metrics['accuracy'],1.)
        self.assertEqual(cm.sum(),1)


if __name__=='__main__':
    unittest.main()
