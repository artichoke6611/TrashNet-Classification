"""独立核验 real_intake_v1 的公开收件清单、验收门与 public_v1 未动。

默认只读取仓库公开 CSV/JSON，不接触原始照片：
    python -B 03_代码/check_real_intake.py

如要重算私有候选文件：--source <解包的96张目录> --private-dir <本机工作区证据目录>。
该可选路径需要 Pillow、numpy 及 audit 过程缓存的 TACO 官方资料；不会将原图写入仓库。
此脚本不修改任何文件。不是 D 的独立实拍验收，也不授予发布许可。
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_DIR = ROOT / "02_数据" / "清单"
REPORT_STATS = ROOT / "04_实验" / "data" / "real_intake_v1" / "statistics.json"
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
EXTERNAL_COUNTS = {"cardboard": 15, "glass": 16, "metal": 15, "paper": 13, "plastic": 13, "trash": 16}
LOCAL_COUNTS = {"cardboard": 1, "glass": 0, "metal": 1, "paper": 3, "plastic": 3, "trash": 0}
HOLD_COUNTS = {"cardboard": 1, "glass": 0, "metal": 1, "paper": 3, "plastic": 1, "trash": 0}
CANDIDATE_COUNTS = {"cardboard": 0, "glass": 0, "metal": 0, "paper": 0, "plastic": 2, "trash": 0}
EXCLUDED_EVIDENCE = Counter({"official_original_geometry_match": 70, "exact_sha256_taco_thumbnail": 16,
                              "pixel_resampling_match_to_taco_thumbnail": 2})
ALLOWED_DISPOSITIONS = {"excluded_external_public", "hold_category", "hold_rules", "substantive_local_candidate"}
PUBLIC_MANIFEST = "b8b211c92bc473ac2791c3eb71bdc63ac13d882da0d07b45c16c8358ee0b89fe"
PUBLIC_COUNT = 2521
INT_AUDIT_FIELDS = ["source_path", "claimed_class", "width", "height", "bytes", "sha256", "source_tag", "taco_id",
                    "official_taco_annotations", "provenance_evidence", "disposition", "proposed_class", "reason_code", "review_note"]


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda: f.read(2 ** 20), b""):
            h.update(part)
    return h.hexdigest()


def check_public_ledger(errors):
    """Validate the ledger as persistent public evidence; all expectations are from the audited results."""
    rows = read_csv(MANIFEST_DIR / "real_intake_v1.csv")
    if len(rows) != 96:
        errors.append(f"real_intake_v1 must have 96 rows; got {len(rows)}")
    if list(rows[0].keys()) != INT_AUDIT_FIELDS:
        errors.append("real_intake_v1 schema changed")
    paths = [r["source_path"] for r in rows]
    if paths != sorted(paths) or len(set(paths)) != len(paths):
        errors.append("candidate paths not sorted unique")
    if any("\\" in p or ":" in p or p.startswith("/") or ".." in p.split("/") for p in paths):
        errors.append("absolute/private path or backslash in intake ledger")
    if any(not p.endswith(".jpg") or p.split("/")[0] != p.split("/")[-1].split("_")[0] for p in paths):
        errors.append("candidate path does not end in jpg or wrong initial class")
    if len({r["sha256"] for r in rows}) != 96 or any(len(r["sha256"]) != 64 for r in rows):
        errors.append("candidate sha256 not 96 distinct SHA-256 values")
    # Never accept rows accidentally published from the private ledger or tags from a stale run.
    for r in rows:
        is_external = "_TACO_" in r["source_path"]
        p = r["source_path"]
        if r["claimed_class"] not in CLASSES:
            errors.append(f"unknown class: {p}")
        if r["source_tag"] != ("external_TACO_named" if is_external else "local_candidate"):
            errors.append(f"source tag mismatch: {p}")
        if r["disposition"] not in ALLOWED_DISPOSITIONS:
            errors.append(f"unexpected disposition: {p}")
        if is_external:
            if r["disposition"] != "excluded_external_public" or not r["taco_id"] or not r["official_taco_annotations"] or not r["provenance_evidence"] or r["proposed_class"]:
                errors.append(f"external row is not consistently excluded: {p}")
            if not r["sha256"] or int(r["bytes"]) <= 0 or int(r["width"]) <= 0 or int(r["height"]) <= 0:
                errors.append(f"external missing bytes/size/hash: {p}")
            if r["taco_id"] != p.rsplit("_TACO_", 1)[1][:-4]:
                errors.append(f"taco id does not match name: {p}")
            if r["provenance_evidence"] == "exact_sha256_taco_thumbnail" and r["taco_id"] not in {"213", "821", "823", "0", "793", "80", "839", "16", "21", "818", "850", "1155", "69", "79", "792", "92"}:
                errors.append(f"exact thumbnail claim not in independently checked original-24 set: {p}")
            if r["provenance_evidence"] == "pixel_resampling_match_to_taco_thumbnail" and r["taco_id"] not in {"14", "43"}:
                errors.append(f"near-thumbnail claim not in checked pair set: {p}")
        else:
            if r["taco_id"] or r["official_taco_annotations"] or r["provenance_evidence"]:
                errors.append(f"TACO evidence present on local candidate: {p}")
            if r["disposition"] == "excluded_external_public" or r["disposition"] == "verified":
                errors.append(f"local candidate disposition invalid: {p}")
            if r["disposition"] == "substantive_local_candidate" and r["claimed_class"] != "plastic":
                errors.append(f"unexpected substantive candidate outside reviewed plastic set: {p}")
            if r["disposition"].startswith("hold_") and not r["reason_code"]:
                errors.append(f"held candidate has no reason: {p}")
            if int(r["width"]) != 1280 or int(r["height"]) != 1706:
                errors.append(f"local candidate dimensions unexpected: {p}")
            if r["claimed_class"] != p.split("/")[0]:
                errors.append(f"local candidate claimed class does not match folder: {p}")
    # No row may designate any candidate as already verified or auto-promote it to real-dev/real-test.
    if any(r["disposition"] not in ALLOWED_DISPOSITIONS for r in rows):
        errors.append("unexpected forward disposition")
    c = Counter(r["claimed_class"] for r in rows if r["disposition"] == "excluded_external_public")
    if c != Counter(EXTERNAL_COUNTS):
        errors.append(f"external counts differ: {c}")
    c = Counter(r["claimed_class"] for r in rows if r["source_tag"] == "local_candidate")
    if c != Counter(LOCAL_COUNTS):
        errors.append(f"local counts differ: {c}")
    c = Counter(r["claimed_class"] for r in rows if r["disposition"] == "substantive_local_candidate")
    if c != Counter(CANDIDATE_COUNTS):
        errors.append(f"substantive local candidate counts differ: {c}")
    c = Counter(r["claimed_class"] for r in rows if r["disposition"] in ("hold_category", "hold_rules"))
    if c != Counter(HOLD_COUNTS):
        errors.append(f"held candidate counts differ: {c}")
    c = Counter(r["provenance_evidence"] for r in rows if r["disposition"] == "excluded_external_public")
    if c != EXCLUDED_EVIDENCE:
        errors.append(f"external evidence counts differ: {c}")
    if any(not r["review_note"] for r in rows):
        errors.append("empty review note")
    return rows


def check_stats_and_counts(rows, errors):
    stats = json.loads(REPORT_STATS.read_text(encoding="utf-8"))
    if stats["version"] != "real_intake_v1" or stats["status"] != "quarantined_intake_only_not_released":
        errors.append("unexpected stats version/status")
    if stats["provenance"]["evidence_tiers"] != dict(EXCLUDED_EVIDENCE):
        errors.append("statistics evidence tiers differ")
    if stats["ledger"]["sha256"] != sha(MANIFEST_DIR / "real_intake_v1.csv"):
        errors.append("statistics ledger sha differs")
    if stats["ledger"]["counts_sha256"] != sha(MANIFEST_DIR / "real_intake_v1_counts.csv"):
        errors.append("statistics counts sha differs")
    if stats["archives"][1]["sha256"] != "c551b99421dbd17e662da37cf9821211d750b9ee1f1c42a0246aca1cc99abf7a":
        errors.append("expanded source archive digest differs")
    if stats["archives"][0]["sha256"] != "851d20f9d6b27b8b43599c66b88fa810d61ffe9753dae52bff3efa467af1df0e":
        errors.append("old archive digest differs")
    rows_counts = read_csv(MANIFEST_DIR / "real_intake_v1_counts.csv")
    if len(rows_counts) != 7 or rows_counts[-1]["name"] != "total":
        errors.append("counts table must include six classes and a total")
        return stats
    for i, cls in enumerate(CLASSES):
        r = rows_counts[i]
        if r["class_id"] != str(i) or r["name"] != cls:
            errors.append(f"wrong class ordering at row {i}")
        expected = {"received_candidates": 16, "excluded_external_public": EXTERNAL_COUNTS[cls],
                    "local_untagged": LOCAL_COUNTS[cls], "hold_for_A": HOLD_COUNTS[cls],
                    "substantive_local_candidates": CANDIDATE_COUNTS[cls], "verified_group_originals": 0,
                    "verified_for_real_test": 0, "verified_for_real_dev": 0, "real_test_min_per_class": 10,
                    "confirmed_real_test_shortfall": 10, "untagged_max_possible_shortfall_if_all_accepted": 10 - LOCAL_COUNTS[cls]}
        for key, val in expected.items():
            if int(r[key]) != val:
                errors.append(f"counts row {cls}: {key}={r[key]} expected {val}")
            if int(stats["classes"][cls][key]) != val:
                errors.append(f"stats class {cls}: {key} differs")
        if stats["classes"][cls]["name_zh"] != r["name_zh"]:
            errors.append(f"Chinese class name differs: {cls}")
    if rows_counts[-1]["verified_for_real_test"] != "0" or rows_counts[-1]["verified_for_real_dev"] != "0":
        errors.append("some unverified photo is counted as valid")
    if rows_counts[-1]["confirmed_real_test_shortfall"] != "60" or rows_counts[-1]["untagged_max_possible_shortfall_if_all_accepted"] != "52":
        errors.append("totals/shortfall differ")
    rel = stats["release"]
    if rel["public_v1_changed"] or rel["formal_full_v1_published"] or rel["real_dev_entries"] or rel["real_test_entries"] or rel["full_v1_manifest_exists"]:
        errors.append("statistics claim an invalid release state")
    return stats


def check_release_files(errors):
    """No full_v1 release may be lying around and public_v1 must have kept its exact identities."""
    for f in ("full_v1.txt", "real_dev.txt", "real_test.txt"):
        if (MANIFEST_DIR / f).exists():
            errors.append(f"unexpected formal release manifest exists: {f}")
    for split in ("real_dev", "real_test"):
        d = ROOT / "02_数据" / "正式版" / split
        if d.exists() and any(p.is_file() for p in d.rglob("*")):
            errors.append(f"unexpected formal real photo folder with files: {split}")
    if sha(MANIFEST_DIR / "public_v1.txt") != PUBLIC_MANIFEST:
        errors.append("public_v1.txt frozen manifest changed")
    n = 0
    for line in (MANIFEST_DIR / "public_v1.txt").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        n += 1
        p = ROOT / "02_数据" / "正式版" / name
        if not p.is_file() or sha(p) != digest:
            errors.append(f"public_v1 file missing or changed: {name}")
            if len(errors) > 20:
                break
    if n != PUBLIC_COUNT:
        errors.append(f"public_v1 manifest should have {PUBLIC_COUNT} entries; got {n}")
    if sha(MANIFEST_DIR / "raw_v1.txt") != "ed83a59e593e0a8dcd05442089ebc5474e3531e93772decedf6e63087def39ab":
        errors.append("raw_v1.txt manifest changed")
    return n


def check_optional_private(source, private_dir, errors):
    """Optional: verify the local photo bytes, linkage and on-disk provenance evidence."""
    from PIL import Image
    import numpy as np
    # Pillow decodes the candidates; NumPy checks pixel similarity. The optional path also
    # re-runs OpenCV SIFT/RANSAC on candidates that need geometric provenance evidence.
    rows = read_csv(MANIFEST_DIR / "real_intake_v1.csv")
    external = [r for r in rows if r["source_tag"] == "external_TACO_named"]
    old = private_dir.parent / "real_audit"
    # The raw input photos are deliberately local; the earlier 24-photo source is used
    # only to cross-check that the larger pack contains all 24 without any byte changes.
    old_src = old / "source"
    # Official annotations and fetched official assets live in the private audit workspace.
    rem = {int(x["taco_id"]): x for x in json.loads((private_dir / "taco_remote_results.json").read_text(encoding="utf-8"))}
    geo = {x["id"]: x for x in json.loads((private_dir / "taco_geometric_comparison.json").read_text(encoding="utf-8"))}
    got = {p.relative_to(source).as_posix(): p for p in sorted(source.rglob("*.jpg"))}
    if set(got) != {r["source_path"] for r in rows} or len(got) != 96:
        errors.append("optional private source must contain exactly the ledger's 96 jpg paths")
        return 0
    for r in rows:
        id = int(r["taco_id"]) if r["taco_id"] else None
        cand = got[r["source_path"]]
        if sha(cand) != r["sha256"]:
            errors.append(f"source sha differs from ledger: {r['source_path']}")
        if (old_src / r["source_path"]).is_file() and sha(old_src / r["source_path"]) != r["sha256"]:
            errors.append(f"old 24 candidate byte relation failed: {r['source_path']}")
        with Image.open(cand) as im:
            im.load()
            if im.format != "JPEG" or im.mode != "RGB" or im.width != int(r["width"]) or im.height != int(r["height"]):
                errors.append(f"candidate decode/size/type differs: {r['source_path']}")
            if im.getexif():
                errors.append(f"unexpected EXIF present: {r['source_path']}")
        if id is None:
            continue
        rr = rem[id]
        # The remote-results file stores the downloaded official thumbnail digest, not our ledger hash.
        # The entry must point to the same candidate reviewed in the ledger.
        if rr.get("source_path") != r["source_path"] or rr.get("official_id", id) != id:
            errors.append(f"cached remote record candidate/id mismatch: {id}")
            continue
        thumb = private_dir / "taco-public-thumbs" / f"{id}.jpg"
        if not thumb.is_file():
            # The original 24 official thumbnails were cached by the preceding audit pass.
            thumb = old / "taco-public-thumbs" / f"{id}.jpg"
        if not thumb.is_file():
            errors.append(f"official thumbnail cache has no file for id {id}")
            continue
        full = private_dir / "taco-official-full" / f"{id}.jpg"
        thumb_sha = sha(thumb)
        if thumb_sha != rr["official_thumb_sha256"]:
            errors.append(f"official thumbnail cache changed: {id}")
        if rr["exact_sha256_match"]:
            if r["provenance_evidence"] != "exact_sha256_taco_thumbnail" or r["sha256"] != thumb_sha:
                errors.append(f"exact thumbnail claim fails: {id}")
        elif r["provenance_evidence"] == "pixel_resampling_match_to_taco_thumbnail":
            with Image.open(cand) as a, Image.open(thumb) as b:
                aa = np.asarray(a.convert("RGB"), np.float32)
                bb = np.asarray(b.convert("RGB"), np.float32)
                if aa.shape != bb.shape:
                    errors.append(f"thumbnail pixel shape mismatch: {id}")
                else:
                    mad = float(np.abs(aa - bb).mean())
                    if mad > 3 or float(np.corrcoef(aa.ravel(), bb.ravel())[0, 1]) < 0.998:
                        errors.append(f"thumbnail correspondence weakened: {id}")
                    if thumb_sha == r["sha256"]:
                        errors.append(f"near-thumbnail incorrectly claimed exact: {id}")
            if id not in (14, 43):
                errors.append(f"unexpected pixel-resampling only tier: {id}")
        else:
            g = geo.get(id)
            if r["provenance_evidence"] != "official_original_geometry_match" or g is None:
                errors.append(f"missing SIFT evidence: {id}")
                continue
            if (g["inliers"] < 36 or g["inliers"] / g["good_matches"] < 0.83
                    or abs(g["rotation_deg"]) > 0.03 or g["scale_estimate"] > 1.5 or g["scale_estimate"] < 0.25):
                errors.append(f"SIFT evidence weaker than recorded threshold: {id}")
            # Re-run local descriptor matching and RANSAC against the official original.
            import cv2
            with Image.open(cand) as a, Image.open(full) as b:
                c = np.asarray(a.convert("RGB"))
                scale = 960 / max(b.size)
                o = np.asarray(b.convert("RGB").resize((round(b.width * scale), round(b.height * scale)), Image.Resampling.LANCZOS))
                sift = cv2.SIFT_create(nfeatures=2000)
                kc, dc = sift.detectAndCompute(cv2.cvtColor(c, cv2.COLOR_RGB2GRAY), None)
                ko, do = sift.detectAndCompute(cv2.cvtColor(o, cv2.COLOR_RGB2GRAY), None)
                if dc is None or do is None:
                    errors.append(f"no local descriptors: {id}")
                    continue
                good = [m for m, n in cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, do, k=2) if m.distance < 0.7 * n.distance]
                if len(good) < 4:
                    errors.append(f"too few feature matches: {id}")
                else:
                    a_pts = np.float32([kc[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
                    b_pts = np.float32([ko[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
                    M, mask = cv2.estimateAffinePartial2D(a_pts, b_pts, method=cv2.RANSAC, ransacReprojThreshold=3, maxIters=2000)
                    inliers = int(mask.sum()) if mask is not None else 0
                    if M is None or inliers < 36 or inliers / len(good) < 0.83 or abs(float(np.degrees(np.arctan2(M[1, 0], M[0, 0])))) > 0.05:
                        errors.append(f"recomputed SIFT evidence too weak: {id}")
    # All original 24 must be byte-identical within the new 96-photo package.
    old_paths = {p.relative_to(old_src).as_posix() for p in old_src.rglob("*.jpg")}
    if len(old_paths) != 24:
        errors.append("optional prior audit source should hold the original 24 photos")
    for p in old_paths:
        if p not in got or old_src.joinpath(p).read_bytes() != got[p].read_bytes():
            errors.append(f"old->new byte relation differs: {p}")
    return len(got)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="可选：仅在本地解包的96张目录，重算候选来源证据")
    parser.add_argument("--private-dir", type=Path, help="可选：本地 work/real_audit96 证据缓存目录；不会写出")
    args = parser.parse_args()
    if bool(args.source) != bool(args.private_dir):
        parser.error("--source 与 --private-dir 必须同时提供")
    errors = []
    rows = check_public_ledger(errors)
    check_stats_and_counts(rows, errors)
    n = check_release_files(errors)
    priv = 0
    if args.source and args.private_dir:
        priv = check_optional_private(args.source.resolve(), args.private_dir.resolve(), errors)
    if errors:
        for e in errors:
            print("FAIL:", e)
        raise SystemExit(1)
    print(f"intake 96 OK; external_public_excluded 88; local_untagged 8; substantive_local_candidates 2; held_for_A 6; verified_real 0")
    print(f"public_v1 {n} files unchanged; no full_v1 / real_test / real_dev release. {('private evidence checked for ' + str(priv) + ' files') if priv else 'public-only verification'}")


if __name__ == "__main__":
    main()
