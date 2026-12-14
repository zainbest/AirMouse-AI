import json
import tempfile
import unittest
from pathlib import Path

from airmouse.core.config import AppConfig
from airmouse.core.errors import ConfigError
from airmouse.core.events import EventBus


class ConfigTests(unittest.TestCase):
    def test_defaults_are_valid(self):
        AppConfig().validate()

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            cfg = AppConfig()
            cfg.camera.width = 1280
            cfg.camera.height = 720
            cfg.save(p)
            self.assertEqual(AppConfig.load(p).camera.width, 1280)

    def test_missing_file_gives_defaults(self):
        self.assertEqual(AppConfig.load(Path("nope.json")).camera.fps, 30)

    def test_partial_and_unknown_keys(self):
        cfg = AppConfig.from_dict({"camera": {"fps": 15, "bogus": 1}, "zzz": 5})
        self.assertEqual(cfg.camera.fps, 15)
        self.assertEqual(cfg.camera.width, 640)

    def test_rejects_bad_values(self):
        for bad in ({"camera": {"fps": 0}}, {"hand": {"min_detection_confidence": 2.0}},
                    {"camera": {"width": "wide"}}, {"camera": {"mirror": 1}}, {"log_level": "LOUD"}):
            with self.assertRaises(ConfigError, msg=str(bad)):
                AppConfig.from_dict(bad)

    def test_corrupt_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "c.json"
            p.write_text("{not json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                AppConfig.load(p)


class EventBusTests(unittest.TestCase):
    def test_publish_unsubscribe_and_isolation(self):
        bus, got = EventBus(), []
        bus.subscribe("t", lambda p: (_ for _ in ()).throw(RuntimeError("bad subscriber")))
        unsub = bus.subscribe("t", got.append)
        bus.publish("t", 1)
        unsub()
        bus.publish("t", 2)
        self.assertEqual(got, [1])


class FingerConfigTests(unittest.TestCase):
    def test_defaults_and_old_config_files_still_load(self):
        cfg = AppConfig.from_dict({"camera": {"fps": 20}})   # a Phase 1-2 file without a 'finger' section
        self.assertEqual(cfg.finger.smoothing_frames, 3)

    def test_override_and_validation(self):
        self.assertEqual(AppConfig.from_dict({"finger": {"smoothing_frames": 5}}).finger.smoothing_frames, 5)
        for bad in ({"finger_up_threshold": 1.5}, {"min_pose_confidence": -1.0},
                    {"smoothing_frames": 0}, {"default_aspect_ratio": 0.0}, {"max_missing_frames": -1}):
            with self.assertRaises(ConfigError, msg=str(bad)):
                AppConfig.from_dict({"finger": bad})
