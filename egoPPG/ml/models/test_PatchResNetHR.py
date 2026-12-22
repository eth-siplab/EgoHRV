import unittest

import torch

from ml.models.PatchResNetHR import PatchResNetHR


class PatchResNetHRTest(unittest.TestCase):
    def test_tokenizer_reduces_each_patch_to_one_channel(self):
        model = PatchResNetHR(
            image_height=32,
            image_width=32,
            patch_size=16,
            hidden_channels=8,
            num_blocks=1,
        )
        with torch.no_grad():
            model.patch_projection.weight.fill_(1.0)
            model.patch_projection.bias.zero_()

        video = torch.zeros(1, 1, 2, 32, 32)
        video[:, :, :, :16, 16:] = 1.0
        video[:, :, :, 16:, :16] = 2.0
        video[:, :, :, 16:, 16:] = 3.0
        tokens = model.tokenize(video)

        self.assertEqual(tokens.shape, (1, 4, 2))
        expected = torch.tensor([0.0, 256.0, 512.0, 768.0]).view(1, 4, 1).expand_as(tokens)
        torch.testing.assert_close(tokens, expected)

    def test_eight_block_model_returns_one_hr_and_backpropagates(self):
        model = PatchResNetHR(hidden_channels=16, num_blocks=8)
        block_schedule = [
            (block.in_channels, block.out_channels, block.downsample)
            for block in model.backbone.blocks
        ]
        self.assertEqual(
            block_schedule,
            [
                (16, 16, False),
                (16, 16, True),
                (16, 16, False),
                (16, 16, True),
                (16, 32, False),
                (32, 32, True),
                (32, 32, False),
                (32, 32, True),
            ],
        )
        video = torch.randn(2, 1, 128, 48, 128)
        prediction = model(video)

        self.assertEqual(prediction.shape, (2,))
        self.assertTrue(torch.all((prediction >= 25.0) & (prediction <= 200.0)))
        prediction.sum().backward()
        self.assertIsNotNone(model.patch_projection.weight.grad)
        self.assertTrue(torch.isfinite(model.patch_projection.weight.grad).all())


if __name__ == "__main__":
    unittest.main()
