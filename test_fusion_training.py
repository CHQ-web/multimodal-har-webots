import unittest
import torch

from train_fusion_v2 import TrainingStep


class TrainingTests(unittest.TestCase):
    def test_sampler_matches_old_batches(self):
        def make(size):
            return torch.utils.data.DataLoader(range(403), batch_size=size, shuffle=True,
                         generator=torch.Generator().manual_seed(2026))
        small, full = make(32), make(403)
        for _ in range(3):
            self.assertTrue(torch.equal(torch.cat(list(small)), list(full)[0]))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_graph_matches_eager_including_tail(self):
        class Example(torch.nn.Linear):
            def forward(self, x, motion):
                return super().forward(x + motion)

        torch.manual_seed(2026)
        with torch.cuda.stream(torch.cuda.Stream()):
            train = (torch.randn(355, 4, device="cuda"), torch.randn(355, 4, device="cuda"),
                     torch.arange(355, device="cuda") % 3)
            criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1.2, 1., .9], device="cuda"))
            eager, graph = Example(4, 3).cuda(), Example(4, 3).cuda()
            graph.load_state_dict(eager.state_dict())
            cfg = dict(batch_size=32, lr=.001, weight_decay=.0001)
            steps = [TrainingStep(m, train, criterion, dict(cfg, cuda_graph=flag))
                     for m, flag in [(eager, False), (graph, True)]]
            for _ in range(3):
                order = torch.randperm(355, device="cuda")
                a, b = [s.epoch(order) for s in steps]
                self.assertAlmostEqual(a, b, places=6)
                for x, y in zip(eager.parameters(), graph.parameters()):
                    torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)
            self.assertEqual(steps[1].steps, 36)


if __name__ == "__main__":
    unittest.main()
