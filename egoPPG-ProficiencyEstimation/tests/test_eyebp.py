"""Contract and leakage checks for the EyeBP proficiency adapter."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from prepare_eyebp_features import cache_exports
from bp_features import FEATURE_DIMS, load_take_features, hr_style_bp_summary
from evaluate_eyebp_proficiency import LABEL_NAMES, check_splits, read_annotations


class EyeBPTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.export = self.root / "export.npz"
        self.data = dict(calibrated=False, model_id=1, fold=9, seed=1,
                         session=np.asarray(["take_a", "take_a"]),
                         start_s=np.asarray([0., 60.]), end_s=np.asarray([30., 90.]),
                         target_names=np.asarray(["SBP", "DBP", "MAP"]),
                         surrogate_conditioned_delta_bp=np.asarray([[1, 2, 3], [3, 4, 5]], np.float32),
                         joint_features=np.ones((2, 96), np.float32),
                         features=np.ones((2, 147), np.float32))

    def cache(self):
        np.savez(self.export, **self.data)
        return cache_exports([self.export], self.root / "cache", 1)

    def test_pooling_and_provenance(self):
        self.cache()
        np.testing.assert_allclose(load_take_features(self.root / "cache", "take_a"), [2, 3, 4, 1, 1, 1])
        for bank, dimension in FEATURE_DIMS.items():
            self.assertEqual(load_take_features(self.root / "cache", "take_a", bank).shape, (dimension,))
        with self.assertRaises(ValueError):
            load_take_features(self.root / "cache", "take_a", model=2)
        with self.assertRaises(FileExistsError):
            self.cache()

    def test_calibrated_or_mixed_models_rejected(self):
        for key, value in (("calibrated", True), ("model_id", 2)):
            original = self.data[key]
            self.data[key] = value
            with self.assertRaises(ValueError):
                self.cache()
            self.data[key] = original

    def test_overlap_nonfinite_and_empty_rejected(self):
        self.data["start_s"][1] = 10
        self.data["end_s"][1] = 40
        with self.assertRaises(ValueError):
            self.cache()
        self.data["start_s"][1] = 60
        self.data["end_s"][1] = 90
        self.data["features"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            self.cache()
        with self.assertRaises(ValueError):
            cache_exports([], self.root / "empty", 1)

    def test_repeated_take_cannot_reset_history(self):
        np.savez(self.export, **self.data)
        with self.assertRaises(ValueError):
            cache_exports([self.export, self.export], self.root / "cache", 1)

    def test_participant_leakage_rejected(self):
        splits = dict(train={"a": 0}, val={"b": 1}, test={"c": 2})
        with self.assertRaises(ValueError):
            check_splits(splits, dict(a="p1", b="p1", c="p2"))
        self.assertFalse(any(check_splits(splits, dict(a="p1", b="p2", c="p3")).values()))

    def test_mean_tokens_fit_train_only(self):
        from prepare_eyebp_original_protocol import training_token_means
        self.data["surrogate_conditioned_delta_bp"] = np.asarray([[1, 2, 3], [3, 4, 5]], np.float32)
        np.savez(self.root / "train.npz", **self.data)
        self.data["surrogate_conditioned_delta_bp"] = np.full((2, 3), 10000, np.float32)
        np.savez(self.root / "heldout.npz", **self.data)
        means, counts, included, hashes = training_token_means(self.root, {"train", "short_train"})
        np.testing.assert_array_equal(means["surrogate_conditioned_delta_bp"], [2, 3, 4])
        self.assertEqual(included, ["train"])
        self.assertEqual(counts["surrogate_conditioned_delta_bp"], 2)
        summary = hr_style_bp_summary(means["surrogate_conditioned_delta_bp"][None]).reshape(3, 5)
        np.testing.assert_array_equal(summary[:, 0], [2, 3, 4])
        np.testing.assert_array_equal(summary[:, [1, 4]], 0)

    def test_repository_hrv_interleaving_is_preserved(self):
        from hrv_features import load_hrv_tokens
        np.save(self.root / "take_a_hrs.npy", np.asarray([70, -4, 75, -3], np.float32))
        tokens = load_hrv_tokens(self.root, "take_a")
        np.testing.assert_array_equal(tokens[0::2], [70, 75])
        np.testing.assert_array_equal(tokens[1::2], [-4, -3])
        np.save(self.root / "bad_hrs.npy", [70, -4, 75])
        with self.assertRaises(ValueError):
            load_hrv_tokens(self.root, "bad")

    def test_three_seed_pairing_and_sample_standard_deviation(self):
        import json
        import yaml
        from run_eyebp_hrv_three_seeds import prepare, aggregate
        source = self.root / "source"
        source.mkdir(); (source / "runtime_snapshot").mkdir()
        (source / "protocol.json").write_text("{}")
        for view, seed in (("ego", 10), ("exo", 0)):
            cfg = dict(RNG_SEED=seed, NUM_GPUS=2, TRAIN={}, TEST={}, OUTPUT_DIR="old")
            (source / f"video_{view}_bp_hrv.yaml").write_text(yaml.safe_dump(cfg))
        output = self.root / "seeds"
        prepare(source, output)
        for seed in (0, 1, 2):
            for view in ("ego", "exo"):
                cfg = yaml.safe_load((output / f"seed_{seed}/{view}.yaml").read_text())
                self.assertEqual(cfg["RNG_SEED"], seed)
                self.assertEqual(cfg["NUM_GPUS"], 1 if view == "ego" else 2)
                self.assertEqual(cfg["TRAIN"]["BATCH_SIZE"], cfg["NUM_GPUS"])
            result = dict(test_takes=["same_take"], results={"Overall": dict(
                n=1, ego_bp_hrv=40 + seed * 10, exo_bp_hrv=41 + seed * 10,
                ego_exo_bp_hrv=42 + seed * 10)})
            (output / f"seed_{seed}/proficiency_bp_hrv_metrics.json").write_text(json.dumps(result))
        self.assertTrue((output / "seed_0/video_exo_bp").is_symlink())
        self.assertFalse((output / "seed_0/video_ego_bp").exists())
        aggregate(output)
        result = json.loads((output / "three_seed_metrics.json").read_text())["results"][0]
        self.assertEqual(result["ego_bp_hrv_mean"], 50.)
        self.assertEqual(result["ego_bp_hrv_std"], 10.)

    @unittest.skipUnless(importlib.util.find_spec("fvcore"), "Requires TimeSformer environment")
    def test_joint_fusion_uses_both_inputs_and_masks_padding(self):
        import torch
        sys.path.insert(0, str(ROOT))
        from timesformer.models.vit import VisionTransformer
        from timesformer.datasets.loader import bp_hrv_collate
        torch.manual_seed(5)
        samples = []
        for i, length in enumerate((3, 1)):
            samples.append(([torch.randn(3, 2, 16, 16), torch.randn(15),
                             torch.randn(length), torch.randn(length)], i, i, {}))
        inputs, labels, indices, meta = bp_hrv_collate(samples)
        self.assertEqual(inputs[1].shape, (2, 15))
        self.assertEqual(inputs[2].shape, (2, 3))
        np.testing.assert_array_equal(inputs[4].numpy(), [3, 1])
        model = VisionTransformer(img_size=16, patch_size=16, embed_dim=24, depth=1,
                                  num_heads=3, num_frames=2, num_classes=4,
                                  use_bp=True, use_hrv=True, use_bp_hrv=True,
                                  bp_feature_dim=15, drop_path_rate=0).eval()
        output = model(inputs)
        self.assertTrue(torch.isfinite(output).all())
        output.sum().backward()
        self.assertGreater(model.bp_proj[1].weight.grad.abs().sum().item(), 0)
        self.assertGreater(model.phys_proj.weight.grad.abs().sum().item(), 0)
        changed = [x.clone() for x in inputs]
        changed[1] = changed[1].flip(-1)
        self.assertFalse(torch.allclose(output, model(changed)))
        changed = [x.clone() for x in inputs]
        changed[3][0] += torch.tensor([2., -3., 4.])
        self.assertFalse(torch.allclose(output, model(changed)))
        changed = [x.clone() for x in inputs]
        changed[2][1, 1:] = 10000
        changed[3][1, 1:] = -10000
        torch.testing.assert_close(output, model(changed))

    @unittest.skipUnless(importlib.util.find_spec("fvcore"), "Requires TimeSformer environment")
    def test_running_bp_config_without_joint_flag_remains_compatible(self):
        import torch
        sys.path.insert(0, str(ROOT))
        from timesformer.config.defaults import get_cfg
        from timesformer.datasets.loader import _select_collate_fn
        from timesformer.datasets.egoexo4d import Egoexo4d
        cfg = get_cfg()
        cfg.DATA.USE_BP = True
        del cfg.DATA["USE_BP_HRV"]  # Same schema as the already-running BP worker.
        self.assertIsNone(_select_collate_fn(cfg))
        self.cache()
        (self.root / "train.csv").write_text("/data/takes/take_a/frame_aligned_videos/downscaled/448/aria01_214-1.mp4 1\n")
        cfg.DATA.PATH_TO_DATA_DIR = str(self.root)
        cfg.DATA.BP_FEATURE_DIR = str(self.root / "cache")
        dataset = Egoexo4d(cfg, "train")
        self.assertEqual(len(dataset), 1)
        self.assertEqual(len(dataset._bps), 1)
        cfg.MODEL.ARCH = "vit"
        cfg.DATA.TRAIN_JITTER_SCALES = [16, 16]
        cfg.DATA.TRAIN_CROP_SIZE = 16
        cfg.DATA.NUM_FRAMES = 2
        import timesformer.datasets.egoexo4d as dataset_module
        frames = torch.zeros(2, 16, 16, 3, dtype=torch.uint8)
        with patch.object(dataset_module.container, "get_video_container", return_value=object()), \
             patch.object(dataset_module.decoder, "decode", return_value=(frames, 0, 1)):
            inputs, label, index, meta = dataset[0]
        self.assertEqual(tuple(inputs[1].shape), (6,))

    def test_official_proficiency_target_mapping(self):
        import json
        path = self.root / "annotations.json"
        path.write_text(json.dumps({"annotations": [dict(
            video_paths={"ego": f"takes/take_{i}/frame_aligned_videos/aria01_214-1.mp4"},
            proficiency_score=label, scenario_name="Cooking") for i, label in enumerate(LABEL_NAMES)]}))
        annotations = read_annotations([path])
        self.assertEqual([annotations[f"take_{i}"]["label"] for i in range(4)], list(range(4)))

    def test_exo_probabilities_are_averaged_per_take(self):
        from finalize_eyebp_table import load_view
        directory = self.root / "video_exo_bp/results"
        directory.mkdir(parents=True)
        splits = self.root / "covered_exo_splits"
        splits.mkdir()
        (splits / "test.csv").write_text(
            "/data/takes/a/frame_aligned_videos/downscaled/448/cam01.mp4 1\n"
            "/data/takes/a/frame_aligned_videos/downscaled/448/cam02.mp4 1\n")
        logits = np.asarray([[3., 0., 0., 0.], [0., 1., 0., 0.]])
        np.save(directory / "predictions.npy", logits)
        np.save(directory / "labels.npy", [1, 1])
        probabilities, labels = load_view(self.root, "exo")
        exp = np.exp(logits)
        np.testing.assert_allclose(probabilities["a"], (exp / exp.sum(1, keepdims=True)).mean(0))
        self.assertEqual(labels, {"a": 1})

    def test_existing_export_origins_and_native_imu_are_reused(self):
        import torch
        torch.set_num_threads(2)
        import extract_egoexo_eyebp as extraction
        template = np.zeros((240, 640), np.uint8)
        template[:, :320], template[:, 320:] = 20, 80
        frames = np.broadcast_to(template, (303, 240, 640))
        times = 30 + np.arange(303, dtype=np.float64) / 10
        row = dict(et_first_observed_sec=.1, imu_first_timestamp_sec=100.,
                   overlap_start_relative_sec=.1, et_path="eye.mp4", imu_path="imu.vrs")
        imu = np.ones((300, 6), np.float32)
        imu_times = 130.1 + np.arange(300) / 10
        def descriptor(t, acc, gyro, start, end):
            np.testing.assert_array_equal(t, imu_times)
            self.assertAlmostEqual(start, 130.1)
            self.assertAlmostEqual(end, 160.1)
            self.assertEqual(acc.shape, (300, 3))
            return np.ones(24, np.float32)
        with patch.object(extraction, "read_mp4_window", return_value=(frames, times)) as eye_read, \
             patch.object(extraction, "read_right_imu_window", return_value=(imu, imu_times)) as imu_read:
            video, vector, qc = extraction.load_window(self.root, row, 30, descriptor)
        self.assertAlmostEqual(eye_read.call_args.args[1], 30.1)
        self.assertAlmostEqual(imu_read.call_args.args[1], 130.1)
        self.assertEqual(video.shape, (900, 48, 128))
        self.assertEqual(video.dtype, np.uint8)
        np.testing.assert_array_equal(video[0, 0, [0, 64]], [20, 80])
        self.assertEqual(qc["native_right_imu_samples"], 300)

    @unittest.skipUnless(importlib.util.find_spec("fvcore"), "Requires TimeSformer environment")
    def test_bp_fusion_has_gradients_and_changes_predictions(self):
        import torch
        sys.path.insert(0, str(ROOT))
        from timesformer.models.vit import VisionTransformer
        torch.manual_seed(3)
        for dimension in FEATURE_DIMS.values():
            model = VisionTransformer(img_size=16, patch_size=16, embed_dim=24, depth=1,
                                      num_heads=3, num_frames=2, num_classes=4,
                                      use_bp=True, bp_feature_dim=dimension, drop_path_rate=0).eval()
            video = torch.randn(2, 3, 2, 16, 16)
            bp = torch.randn(2, dimension)
            output = model([video, bp])
            output.sum().backward()
            self.assertGreater(model.bp_proj[1].weight.grad.abs().sum().item(), 0)
            self.assertFalse(torch.allclose(output, model([video, bp.flip(-1)])))
            self.assertEqual(tuple(output.shape), (2, 4))
            self.assertTrue(torch.isfinite(output).all())

    @unittest.skipUnless(importlib.util.find_spec("fvcore"), "Requires TimeSformer environment")
    def test_checkpointing_preserves_forward_and_gradients(self):
        import torch
        sys.path.insert(0, str(ROOT))
        from timesformer.models.vit import VisionTransformer
        torch.manual_seed(7)
        plain = VisionTransformer(img_size=16, patch_size=16, embed_dim=24, depth=2,
                                  num_heads=3, num_frames=2, num_classes=4, use_bp=True,
                                  bp_feature_dim=15, drop_path_rate=0).train()
        import copy
        recomputed = copy.deepcopy(plain)
        recomputed.activation_checkpoint = True
        inputs = [torch.randn(2, 3, 2, 16, 16), torch.randn(2, 15)]
        a, b = plain(inputs), recomputed(inputs)
        torch.testing.assert_close(a, b)
        a.sum().backward(); b.sum().backward()
        for p, q in zip(plain.parameters(), recomputed.parameters()):
            if p.grad is not None:
                torch.testing.assert_close(p.grad, q.grad)
        self.assertEqual(plain.bp_proj[1].out_features, 50)


if __name__ == "__main__":
    unittest.main()
