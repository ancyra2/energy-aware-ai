"""Small exact fixtures for descriptive ranking and pipeline arithmetic."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
SCRIPTS=Path(__file__).resolve().parents[1]/'scripts'
with patch.object(sys,'path',[str(SCRIPTS),*sys.path]):
    import analyze_pi_prediction_utility as m


def rows(actual,predicted):
    return [{'condition_id':str(i),'actual':a,'predicted':p} for i,(a,p) in enumerate(zip(actual,predicted))]


class UtilityTests(unittest.TestCase):
    def test_perfect_and_reversed_ranking(self):
        a=m.choice(rows([1,2,3],[1,2,3]));b=m.choice(rows([1,2,3],[3,2,1]))
        self.assertEqual(a['spearman'],1);self.assertEqual(a['excess_cost'],0)
        self.assertEqual(b['spearman'],-1);self.assertEqual(b['excess_percentage'],200)
        self.assertEqual(b['pair_ordering']['discordant'],3)

    def test_ties_are_explicit_and_lexical(self):
        r=m.choice(rows([3,1,1],[2,2,4]))
        self.assertEqual(r['predicted_choice'],'0')
        self.assertEqual(r['predicted_minimum_ties'],['0','1'])
        self.assertEqual(r['observed_minimum_ties'],['1','2'])
        self.assertEqual(r['pair_ordering']['predicted_tie_only'],1)
        self.assertEqual(r['pair_ordering']['actual_tie_only'],1)
        self.assertEqual(m.average_ranks([2,2,4]),[1.5,1.5,3])

    def test_constant_ranking_is_unavailable(self):
        self.assertIsNone(m.choice(rows([1,2,3],[1,1,1]))['spearman'])

    def test_nonpositive_predictions_not_clipped(self):
        r=m.choice(rows([2,1],[-1,1]));self.assertEqual(r['predicted_choice'],'0')
        self.assertEqual(r['excess_cost'],1)

    def test_pipeline_components(self):
        s={'measured_images':10,'wall_clock_measured_duration_s':1,
           'summed_inference_duration_s':0.8,'preparation_duration_s':0.15,
           'transfer_duration_s':0.02,'overhead_duration_s':0.2}
        r=m.component_row(s,{'run_id':'a'})
        self.assertAlmostEqual(r['residual_loop_ms_per_image'],3)
        self.assertAlmostEqual(r['nonforward_percentage'],20)
        self.assertAlmostEqual(r['pipeline_ms_per_image'],100)
        s['preparation_duration_s']=0.5
        with self.assertRaises(ValueError):m.component_row(s,{})

    def test_sets_and_crossfit_labels(self):
        predictions=[]
        for target in m.TARGETS:
            for method in m.METHODS:
                for i,(model,family) in enumerate(m.FAMILIES.items()):
                    for batch in (1,2,4):
                        predictions.append({'target':target,'method':method,'model':model,
                            'condition_id':f'{model}:b{batch}','held_out_family':family,
                            'batch_size':batch,'actual':(i+1)/batch,'predicted':(i+1)/batch})
        decisions,errors=m.analyze(predictions)
        self.assertEqual(len(decisions),84);self.assertEqual(len(errors),92)
        for r in decisions:
            self.assertEqual(r['same_outer_fit'],r['choice_type'].startswith('within_'))
            self.assertEqual(r['excess_cost'],0)
        predictions.pop()
        with self.assertRaises(ValueError):m.analyze(predictions)

    def test_invalid_costs(self):
        for actual,pred in [([0,1],[1,2]),([1,2],[float('nan'),1])]:
            with self.assertRaises(ValueError):m.choice(rows(actual,pred))


if __name__=='__main__':unittest.main()
