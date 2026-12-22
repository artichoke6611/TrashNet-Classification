"""收件审计回归：无需原始照片，验证公开台账的一致性、缺口计数和发布门。

在项目根目录执行：
    python -B -m unittest discover -s 03_代码 -p "test_intake.py" -v
私有原图验证由 check_real_intake.py 的 --source/--private-dir 可选路径完成。
"""
import csv
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_real_intake as audit


class TestIntakePublic(unittest.TestCase):
    def test_public_ledger_and_statistics_pass(self):
        errors = []
        rows = audit.check_public_ledger(errors)
        audit.check_stats_and_counts(rows, errors)
        self.assertEqual(errors, [])
        self.assertEqual(len(rows), 96)
        self.assertEqual(len({r["sha256"] for r in rows}), 96)
        self.assertEqual(len({r["source_path"] for r in rows}), 96)

    def test_taco_zero_is_not_missing(self):
        rows = audit.read_csv(audit.MANIFEST_DIR / "real_intake_v1.csv")
        zero = next(r for r in rows if r["source_path"] == "glass/glass_TACO_0.jpg")
        self.assertEqual(zero["taco_id"], "0")
        self.assertEqual(zero["disposition"], "excluded_external_public")
        self.assertTrue(all(r["taco_id"] == "" for r in rows if r["source_tag"] == "local_candidate"))

    def test_nothing_auto_promoted_to_real_test(self):
        counts = audit.read_csv(audit.MANIFEST_DIR / "real_intake_v1_counts.csv")
        stats = json.loads(audit.REPORT_STATS.read_text(encoding="utf-8"))
        self.assertEqual(len(counts), 7)
        self.assertEqual(sum(int(r["received_candidates"]) for r in counts[:6]), 96)
        self.assertEqual(sum(int(r["excluded_external_public"]) for r in counts[:6]), 88)
        self.assertEqual(sum(int(r["local_untagged"]) for r in counts[:6]), 8)
        self.assertEqual(sum(int(r["hold_for_A"]) for r in counts[:6]), 6)
        self.assertEqual(sum(int(r["substantive_local_candidates"]) for r in counts[:6]), 2)
        self.assertTrue(all(r["verified_for_real_test"] == r["verified_for_real_dev"] == "0" for r in counts))
        self.assertEqual(counts[-1]["confirmed_real_test_shortfall"], "60")
        self.assertEqual(counts[-1]["untagged_max_possible_shortfall_if_all_accepted"], "52")
        self.assertFalse(stats["release"]["formal_full_v1_published"])
        self.assertEqual(stats["status"], "quarantined_intake_only_not_released")

    @unittest.skipUnless((audit.MANIFEST_DIR.parent / "正式版").is_dir(), "需 B 本地正式图片目录")
    def test_public_v1_untouched_and_no_full_release(self):
        errors = []
        n = audit.check_release_files(errors)
        self.assertEqual(errors, [])
        self.assertEqual(n, 2521)

    def test_promoting_candidate_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mdir = base / "manifest"
            sdir = base / "report"
            sdir.mkdir(parents=True)
            mdir.mkdir()
            for name in ("real_intake_v1.csv", "real_intake_v1_counts.csv"):
                shutil.copyfile(audit.MANIFEST_DIR / name, mdir / name)
            shutil.copyfile(audit.REPORT_STATS, sdir / "statistics.json")
            with (mdir / "real_intake_v1.csv").open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = list(reader)
            rows[0]["disposition"] = "verified_real_test"   # 不得以未核验的候选充有效实拍
            with (mdir / "real_intake_v1.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            errors = []
            with mock.patch.object(audit, "MANIFEST_DIR", mdir), mock.patch.object(audit, "REPORT_STATS", sdir / "statistics.json"):
                changed = audit.check_public_ledger(errors)
                audit.check_stats_and_counts(changed, errors)
            self.assertTrue(any("disposition" in e or "counts" in e for e in errors), errors)

    def test_missing_taco_id_zero_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            mdir = Path(tmp) / "manifest"
            mdir.mkdir()
            with (audit.MANIFEST_DIR / "real_intake_v1.csv").open(encoding="utf-8", newline="") as f:
                reader = csv.DictReader(f)
                fields = reader.fieldnames
                rows = list(reader)
            target = next(r for r in rows if r["taco_id"] == "0")
            target["taco_id"] = ""
            with (mdir / "real_intake_v1.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            errors = []
            with mock.patch.object(audit, "MANIFEST_DIR", mdir):
                audit.check_public_ledger(errors)
            self.assertTrue(any("glass_TACO_0.jpg" in e for e in errors), errors)

    def test_statistics_detect_ledger_edit(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            mdir = base / "manifest"
            sdir = base / "report"
            mdir.mkdir()
            sdir.mkdir()
            for name in ("real_intake_v1.csv", "real_intake_v1_counts.csv"):
                shutil.copyfile(audit.MANIFEST_DIR / name, mdir / name)
            shutil.copyfile(audit.REPORT_STATS, sdir / "statistics.json")
            with (mdir / "real_intake_v1.csv").open("a", encoding="utf-8", newline="") as f:
                f.write("\n")
            errors = []
            rows = audit.read_csv(mdir / "real_intake_v1.csv")
            with mock.patch.object(audit, "MANIFEST_DIR", mdir), mock.patch.object(audit, "REPORT_STATS", sdir / "statistics.json"):
                audit.check_stats_and_counts(rows, errors)
            self.assertTrue(any("ledger sha differs" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
