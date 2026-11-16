import unittest
import numpy as np
import torch
from train_four_vote_versions import eligibility, balanced_soft_ce, neutral_minority_eligibility
from train_unanimous_balanced import equal_class_weights


class FourVoteTests(unittest.TestCase):
    def test_neutral_minority_includes_neutral_unanimity(self):
        for votes in [['neutral']*5,['angry']*5,['sadness']*4+['neutral']]:
            self.assertTrue(neutral_minority_eligibility(votes))
        for votes in [['neutral']*4+['angry'],['angry']*4+['sadness'],['angry']*3+['neutral']*2]:
            self.assertFalse(neutral_minority_eligibility(votes))

    def test_selection(self):
        for votes in [['angry']*5, ['neutral']*5, ['angry']*4+['neutral'], ['neutral']*4+['angry']]:
            self.assertTrue(eligibility(votes, False))
            self.assertTrue(eligibility(votes, True))
        self.assertFalse(eligibility(['angry']*4+['sadness'], False))
        self.assertTrue(eligibility(['angry']*4+['sadness'], True))
        for mixed in [True, False]:
            self.assertFalse(eligibility(['angry']*3+['neutral']*2, mixed))

    def test_soft_ratio_preserved_and_gradients(self):
        logits=torch.tensor([[1., 0.], [0., 2.]], requires_grad=True)
        target=torch.tensor([[.8, .2], [0., 1.]])
        weights=torch.tensor([2., 1.])
        loss=balanced_soft_ce(logits, target, weights)
        individual=-(target*torch.log_softmax(logits,1)).sum(1)
        self.assertAlmostEqual(float(loss.detach()),float(((individual[0]*2+individual[1])/3).detach()))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(float(target[0].max()),float(torch.tensor(.8)))

    def test_majority_groups_equal_contribution(self):
        y=np.repeat(np.arange(7),[1,2,3,4,5,6,7])
        weights=equal_class_weights(y)[y]
        np.testing.assert_allclose(np.bincount(y,weights=weights),np.full(7,len(y)/7))


if __name__=='__main__':unittest.main()
