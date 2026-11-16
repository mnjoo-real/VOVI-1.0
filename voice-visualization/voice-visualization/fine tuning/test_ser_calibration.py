import unittest
import numpy as np
from evaluate_ser_calibration import probabilities,fit_temperature,choose_policy,evaluate_policy,matrix_metrics,calibration_metrics


class CalibrationTests(unittest.TestCase):
    def test_soft_temperature_known_solution_and_argmax(self):
        logits=np.tile(np.log([.9,.1]),(120,1));q=np.tile([.6,.4],(120,1))
        fit=fit_temperature(logits,q)
        expected=np.log(9)/np.log(1.5)
        self.assertAlmostEqual(fit['temperature'],expected,places=4)
        self.assertLess(fit['fit_soft_nll'],fit['raw_fit_soft_nll'])
        np.testing.assert_array_equal(probabilities(logits).argmax(1),probabilities(logits,fit['temperature']).argmax(1))

    def test_no_feasible_policy_holds_everything(self):
        p=np.tile([.9,.1,0,0,0,0,0],(120,1));q=np.tile([0,1.,0,0,0,0,0],(120,1))
        policy=choose_policy(p,q)
        self.assertTrue(policy['force_abstain'])
        result,cm=evaluate_policy(p,q,policy)
        self.assertIsNone(result['conditional']['wa'])
        self.assertEqual(result['effective']['wa'],0)
        self.assertEqual(cm[:,7].sum(),120)

    def test_feasible_policy_selects_full_coverage(self):
        p=np.tile([.9,.1,0,0,0,0,0],(120,1));q=np.tile([1.,0,0,0,0,0,0],(120,1))
        policy=choose_policy(p,q)
        self.assertFalse(policy['force_abstain']);self.assertEqual(policy['dev_accepted_all'],120)

    def test_hold_counts_as_miss_and_missing_class_not_dropped(self):
        cm=np.zeros((7,8),int)
        for j in range(7):cm[j,j]=j+1
        cm[0,0]=0;cm[0,7]=1
        full=matrix_metrics(cm);conditional=matrix_metrics(cm[:,:7])
        self.assertAlmostEqual(full['wa'],27/28)
        self.assertAlmostEqual(full['ua'],6/7)
        self.assertEqual(conditional['wa'],1)
        self.assertAlmostEqual(conditional['ua'],6/7)
        self.assertEqual(conditional['present_classes'],6)

    def test_soft_and_hard_calibration_targets_are_distinct(self):
        p=np.tile([.8,.2,0,0,0,0,0],(120,1));q=p.copy()
        result=calibration_metrics(p,q)
        self.assertAlmostEqual(result['soft_top_ece'],0)
        self.assertAlmostEqual(result['hard_top_ece'],.2)
        self.assertAlmostEqual(result['soft_brier'],0)


if __name__=='__main__':unittest.main()
