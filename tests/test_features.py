import copy
import unittest
import torch
from torch import nn

from src.losses.attention_transfer import attention_loss
from src.losses.fitnet import fitnet_loss
from src.models.cifar_resnet import resnet18, resnet34
from src.modules.projection import Projection, parse_pairs
from src.train import build_parser, compute_feature_loss, resolve_config


class FeatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_loss_values(self):
        x = torch.randn(2, 4, 3, 3)
        self.assertEqual(float(fitnet_loss(x, x)), 0.0)
        self.assertEqual(float(attention_loss(x, x)), 0.0)
        self.assertTrue(torch.isfinite(attention_loss(torch.zeros_like(x), x)))

        y = torch.randn_like(x)
        a = x.square().sum(1).flatten(1)
        b = y.square().sum(1).flatten(1)
        expected = ((a / a.norm(dim=1, keepdim=True) - b / b.norm(dim=1, keepdim=True)) ** 2).sum() / 2
        torch.testing.assert_close(attention_loss(x, y), expected)

    def test_validation(self):
        for text in ["bad:layer3", "layer1", "layer1:layer1,layer1:layer1"]:
            with self.assertRaises(ValueError):
                parse_pairs(text)
        with self.assertRaises(ValueError):
            Projection(2, 3, "identity")
        with self.assertRaises(ValueError):
            fitnet_loss(torch.zeros(2, 3, 4, 4), torch.zeros(2, 4, 4, 4))
        with self.assertRaises(ValueError):
            attention_loss(torch.zeros(2, 3, 4, 4), torch.zeros(2, 3, 2, 2))
        with self.assertRaises(ValueError):
            resolve_config(build_parser().parse_args(["--feature-weight", "-1"]))
        with self.assertRaises(ValueError):
            resolve_config(build_parser().parse_args(["--epochs", "1"]))

    def test_gradients_freeze_export(self):
        torch.manual_seed(42)
        s = resnet18()
        p = nn.ModuleList([Projection(128, 256)])
        t = resnet34().eval().requires_grad_(False)
        before = copy.deepcopy(t.state_dict())

        x = torch.randn(2, 3, 32, 32)
        y = torch.tensor([1, 2])
        old_p = p[0].map.weight.detach().clone()
        old_s = s.conv1.weight.detach().clone()

        logits, sf = s.forward_with_features(x)
        with torch.no_grad():
            _, tf = t.forward_with_features(x)
        ce = nn.functional.cross_entropy(logits, y)
        raw = compute_feature_loss(sf, tf, p, {"method": "fitnet", "layer_pairs": "layer2:layer3"})
        torch.testing.assert_close(ce + 0.0 * raw, ce)

        opt = torch.optim.SGD(list(s.parameters()) + list(p.parameters()), lr=0.01)
        (ce + raw).backward()
        opt.step()

        self.assertFalse(torch.equal(old_p, p[0].map.weight))
        self.assertFalse(torch.equal(old_s, s.conv1.weight))
        for k, v in t.state_dict().items():
            torch.testing.assert_close(v, before[k], rtol=0, atol=0)
        self.assertTrue(all(v.grad is None for v in t.parameters()))

        clone = resnet18()
        clone.load_state_dict(s.state_dict(), strict=True)
        clone.eval()
        s.eval()
        with torch.no_grad():
            torch.testing.assert_close(s(x), clone(x))

    def test_multilayer_mean(self):
        sf = {k: torch.randn(2, 3, 4, 4) for k in ["layer2", "layer3"]}
        tf = {k: torch.randn(2, 5, 4, 4) for k in sf}
        value = compute_feature_loss(sf, tf, nn.ModuleList(), {"method": "at", "layer_pairs": "layer2:layer2,layer3:layer3"})
        expected = (attention_loss(sf["layer2"], tf["layer2"]) + attention_loss(sf["layer3"], tf["layer3"])) / 2
        torch.testing.assert_close(value, expected)


if __name__ == "__main__":
    unittest.main()
