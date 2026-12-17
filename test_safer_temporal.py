import subprocess
import sys
import unittest

import torch

from evaluate_ost_temporal import SRC
from masked_gcn_tcn import ReferenceGCNTCN
from safer_lstm import GraphLSTM


class TemporalTests(unittest.TestCase):
    def test_paired_inputs_and_size(self):
        torch.manual_seed(2026)
        tcn = ReferenceGCNTCN().eval()
        torch.manual_seed(2026)
        lstm = GraphLSTM().eval()
        self.assertEqual(sum(p.numel() for p in tcn.parameters()),64995)
        self.assertEqual(sum(p.numel() for p in lstm.parameters()),65260)
        x,m = torch.rand(3,32,17,4),torch.rand(3,32,5)
        x[...,3] = (x[...,3]>.2).float()
        x[:,4:10] = 0
        inputs = []
        tcn.tcn.register_forward_pre_hook(lambda _,args:inputs.append(args[0].transpose(1,2)))
        lstm.lstm.register_forward_pre_hook(lambda _,args:inputs.append(args[0]))
        for net in [tcn,lstm]:
            self.assertEqual(tuple(net(x,m).shape),(3,3))
        torch.testing.assert_close(inputs[0],inputs[1],rtol=0,atol=0)
        torch.testing.assert_close(inputs[0][:,:,64:],m[...,:4])

    def test_causal_prefix(self):
        x = torch.rand(2,32,68)
        changed = x.clone()
        changed[:,16:] = -1
        tcn = ReferenceGCNTCN().eval().tcn
        lstm = GraphLSTM().eval().lstm
        self.assertEqual(1+sum(block.padding for block in tcn),63)
        def sequences(a):
            return tcn(a.transpose(1,2)).transpose(1,2), lstm(a)[0]
        for before,after in zip(sequences(x),sequences(changed)):
            torch.testing.assert_close(before[:,:16],after[:,:16])

    def test_validation_only(self):
        proc = subprocess.run([sys.executable,"-B",str(SRC/"eval.py"),"--mode","full","--split","test"],
                              text=True,capture_output=True)
        self.assertEqual(proc.returncode,2)
        self.assertIn("--split",proc.stderr)
