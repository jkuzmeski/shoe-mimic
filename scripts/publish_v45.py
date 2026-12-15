"""Validate staged long-clip ingestion against v42 and publish a new, separate v45 tag."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def publish(stage: Path, dest: Path):
    stage, dest = stage.resolve(), dest.resolve()
    if dest.name != stage.name or not dest.is_dir():
        raise ValueError("Expected matching staged and existing subject directories")
    for name in ("subject_scale.json", "experimental_metabolics.json"):
        if json.loads((stage / name).read_text()) != json.loads((dest / name).read_text()):
            raise ValueError(f"Unexpected change in {name}")

    paths = {stage / f"{key}_long": dest / f"{key}_v45"
             for key in ("retargeted", "calibrated", "shoe_calibrations")}
    outputs = {}
    intervals = {}
    for split in ("train", "held-out"):
        source = stage / f"multi-{split}-long.txt"
        baseline = dest / f"multi-{split}-v42.txt"
        entries = [Path(p) for p in source.read_text().splitlines() if p]
        relative = [p.relative_to(stage / "calibrated_long") for p in entries]
        expected = [Path(p).relative_to(dest / "calibrated_v42") for p in baseline.read_text().splitlines() if p]
        if sorted(relative) != sorted(expected):
            raise ValueError(f"Changed {split} coverage: {set(relative) ^ set(expected)}")
        for clip, rel in zip(entries, relative, strict=True):
            if not clip.is_file() or rel.parts[1] != split:
                raise ValueError(f"Invalid clip {clip}")
            sidecar = clip.with_suffix(".grf.json")
            times = json.loads(sidecar.read_text())["source_time_s"]
            old = json.loads((dest / "calibrated_v42" / rel).with_suffix(".grf.json").read_text())
            if times != old["source_time_s"] or not times[0] < times[-1]:
                raise ValueError(f"Changed interval {rel}")
            for start, end in intervals.setdefault(clip.stem, []):
                if times[0] <= end and start <= times[-1]:
                    raise ValueError(f"Overlapping source frames for {rel}")
            intervals[clip.stem].append((times[0], times[-1]))
            qc = json.loads((stage / "retargeted_long" / rel).with_suffix(".qc.json").read_text())
            if not all(qc["functional_knee_calibration"][side]["used"] for side in ("left", "right")):
                raise ValueError(f"Inspect functional knee fallback in {rel}")
        outputs[dest / f"multi-{split}-v45.txt"] = "".join(f"{dest / 'calibrated_v45' / p}\n" for p in relative)
    for shoe in ("Dev3", "FR3"):
        info = json.loads((stage / "shoe_calibrations_long" / f"{shoe}_summary.json").read_text())
        if not info["fit_clips"] or any("train" not in Path(p).parts for p in info["fit_clips"]):
            raise ValueError(f"Check {shoe} calibration split")
    for path in (*paths.values(), *outputs):
        if path.exists():
            raise FileExistsError(path)
    for source, target in paths.items():
        shutil.copytree(source, target)
        for path in target.rglob("*.json"):
            content = path.read_text(encoding="utf-8")
            replacements = {**paths, stage / "v3d_exports": dest / "v3d_exports", stage: dest}
            for old, new in replacements.items():
                content = content.replace(json.dumps(str(old))[1:-1], json.dumps(str(new))[1:-1])
            json.loads(content)
            path.write_text(content, encoding="utf-8")
    for path, content in outputs.items():
        path.write_text(content, encoding="utf-8")
    artifacts = list(outputs) + [p for folder in paths.values() for p in folder.rglob("*") if p.is_file()]
    checksums = {str(p.relative_to(dest)): hashlib.sha256(p.read_bytes()).hexdigest() for p in artifacts}
    (stage / "published.json").write_text(json.dumps(checksums, indent=2))
    print(f"{dest.name} published {len(checksums)} files, preserving {len(intervals)} trial splits")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subject", choices=["F06", "F11"])
    parser.add_argument("--stage", type=Path, default=Path("logs/v45-2b/staging"))
    args = parser.parse_args()
    subject = args.subject
    root = Path(__file__).resolve().parents[1]
    publish(root / args.stage / subject, root / "data/subjects" / subject)
