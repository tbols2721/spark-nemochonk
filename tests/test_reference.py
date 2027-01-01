import unittest
import math
import subprocess
import sys
import json
from spark_nemochonk.reference import *

class ReferenceTests(unittest.TestCase):
    def test_scale_boundaries(self):
        self.assertEqual(decode_e8m0(127),1)
        self.assertEqual(decode_e8m0(128),2)
        self.assertEqual(decode_e8m0(0),2**-127)
        self.assertEqual(decode_e8m0(254),2**127)
        for value in (255,-1,True):
            with self.assertRaises(ValueError):decode_e8m0(value)
    def test_mxfp4_packing_and_dot(self):
        a=bytes([0x21])*16
        self.assertEqual(decode_mxfp4_block(a,127),(.5,1.)*16)
        self.assertEqual(mxfp4_dot(bytes([0x22])*16,bytes([0x44])*16,127,127),64)
        self.assertEqual(mxfp4_payload(32),17)
        self.assertEqual(mxfp4_payload(33),34)
        with self.assertRaises(ValueError):decode_mxfp4_block(bytes(15),127)
    def test_resident_and_fixed_state(self):
        kw=dict(context=1024,sequences=2,mxfp4_params=95_200_000_000,bf16_params=0,kv_bytes_per_token=128,fixed_state_bytes_per_sequence=512)
        a=plan('mxfp4-mtp',**kw)
        b=plan('mxfp4-dflash2',**kw,external_draft_bytes=GIB)
        self.assertEqual(a.target_weight_bytes,50_575_000_000)
        self.assertEqual(a.target_kv_bytes,1024*2*128)
        self.assertEqual(a.target_fixed_state_bytes,1024)
        self.assertEqual(b.modeled_total_bytes-a.modeled_total_bytes,GIB)
        with self.assertRaises(ValueError):plan('mxfp4-dflash2',**kw)
        with self.assertRaises(ValueError):plan('mxfp4-mtp',**kw,external_draft_bytes=1)
    def test_greedy_rejection_and_bonus(self):
        self.assertEqual(greedy_verify([5,7,9],[5,8,1,2])['committed_tokens'],[5,8])
        out=greedy_verify([3,4],[3,4,5]);self.assertEqual(out['committed_tokens'],[3,4,5]);self.assertTrue(out['bonus_if_all_accepted'])
        self.assertEqual(greedy_verify([], [7])['committed_tokens'],[7])
        self.assertEqual(greedy_verify([1],[2,3])['accepted_prefix'],0)
        for proposed,target in (([1],[]),([True],[1,2]),([1]*65,[1]*66)):
            with self.assertRaises(ValueError):greedy_verify(proposed,target)
    def test_expected_acceptance(self):
        out=expected_round([.5,.5],1,2,4)
        self.assertAlmostEqual(out['expected_accepted_prefix'],.75)
        self.assertAlmostEqual(out['expected_committed_tokens'],1.75)
        self.assertAlmostEqual(out['hypothetical_speed_ratio'],7/3)
        self.assertEqual(expected_round([0,1],2,2,4)['expected_committed_tokens'],1)
        for probs in ([math.nan],[1.01],[-.01]):
            with self.assertRaises(ValueError):expected_round(probs,1,2,3)
    def test_route_ties_and_validation(self):
        self.assertEqual(route_top_k([.5,.6,.6,.4],2),(1,2))
        with self.assertRaises(ValueError):route_top_k([math.inf],1)
    def test_cli_actual_entrypoint(self):
        out=subprocess.run([sys.executable,'-m','spark_nemochonk','verify','--proposal','1,2','--target','1,3,4'],capture_output=True,text=True,check=True)
        self.assertEqual(json.loads(out.stdout)['committed_tokens'],[1,3])
        out=subprocess.run([sys.executable,'-m','spark_nemochonk','plan','--variant','mxfp4-mtp','--context','2048'],capture_output=True,text=True)
        self.assertNotEqual(out.returncode,0)

if __name__=='__main__':unittest.main()
