"""Collect the result files into the one the page and the README read."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

RESULTS = Path(__file__).parent / "results"
sys.path.insert(0, str(Path(__file__).parents[1]))


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def speed(report: dict, method: str) -> float:
    return statistics.median(r["samples_per_second"] for r in report["runs"][method])


ON_PAGE = {50, 10, 1}  # keyframe spacings worth a row on the page, the README has them all


def row(label: str, detail: str, size: float, decoded: float, rate: float, *, ours: bool = False,
        page: bool = True) -> dict:
    return {"label": label, "detail": detail, "bytes": size, "decodedPerView": round(decoded, 2),
            "samplesPerSecond": round(rate, 2), "ours": ours, "page": page}


def readme_tables(rigs: list[dict]) -> str:
    out = []
    for rig in rigs:
        out += [f"**{rig['title']}.** {rig['detail']}.", "",
                "| What is on disk | How it is read | Size | Decoded per frame used | Samples per second |",
                "| :--- | :--- | ---: | ---: | ---: |"]
        for r in rig["rows"]:
            cells = [r["label"], r["detail"], f"{r['bytes'] / 1e9:.2f} GB", f"{r['decodedPerView']:.1f}",
                     f"{r['samplesPerSecond']:.1f}"]
            out.append("| " + " | ".join(f"**{c}**" if r["ours"] else c for c in cells) + " |")
        out.append("")
    return "\n".join(out).rstrip()


def shuffle_table(shuffle: dict) -> str:
    out = ["| Samples held back | Pairs in a batch from the same second | Memory for samples |",
           "| ---: | ---: | ---: |"]
    out += [f"| {r['pool']:,} | {r['near_pairs']:.1%} | {r['peak_bytes'] / 1e9:.1f} GB |" for r in shuffle["rows"]]
    return "\n".join([*out, f"| true shuffle | {shuffle['true_random']:.1%} | |"])


def fill(text: str, name: str, content: str) -> str:
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    return f"{before}{start}\n{content}\n{end}{after}"


def originals(report: dict) -> list[dict]:
    size, plan = report["rig"]["bytes"], report["planned"]
    seek = plan["seek"]["decoded_per_view"]
    return [
        row("Camera files, untouched", "PyTorch DataLoader with torchcodec", size, seek, speed(report, "torchcodec")),
        row("Camera files, untouched", "one sample at a time, PyAV", size, seek, speed(report, "seek")),
        row("Camera files, untouched", "one sweep, this loader", size, plan["sweep"]["decoded_per_view"],
            speed(report, "sweep"), ours=True),
    ]


def main() -> None:
    court, arena, copies = load("court-1080p"), load("arena-4k"), load("copies-1080p")
    rows = originals(court)
    ours = rows.pop()
    for c in copies["copies"]:
        name = "jpeg" if c["kind"] == "jpeg" else f"g{c['gop']}"
        report = load(f"copies/{name}")
        if c["kind"] == "jpeg":
            rows.append(row("One JPEG per frame", "one sample at a time", c["bytes"], 1, speed(report, "jpeg")))
            jpeg_size = c["bytes"] / copies["original_bytes"]
        else:
            label = "Every frame a keyframe" if c["gop"] == 1 else f"Keyframe every {c['gop']} frames"
            rows.append(row(label, "encoded again, one sample at a time", c["bytes"],
                            report["planned"]["seek"]["decoded_per_view"], speed(report, "seek"),
                            page=c["gop"] in ON_PAGE))
    rows.append(ours)

    a, sweep4k = arena["planned"], speed(arena, "sweep")
    shuffle = load("shuffle-4k")
    pool = next(r for r in shuffle["rows"] if r["pool"] == arena["pool"] and r["lanes"] == arena["lanes"])
    by_gop = {c["gop"]: c for c in copies["copies"] if c["kind"] == "hevc"}
    checked = [load(f"pixels-{name}") for name in ("4k", "1080p")]
    if any(c["identical"] != c["samples"] for c in checked):
        sys.exit("the pixel check failed, so the page can't claim it passed")
    few = arena["planned_with_few_samples"]
    facts = {
        "chip": court["machine"]["chip"], "cores": court["machine"]["cores"],
        "passSamplesPlain": str(arena["count"]),
        "identicalSamples": sum(c["samples"] for c in checked),
        "fewSamples": few["samples"], "fewSweep": round(few["sweep"], 1), "fewSeek": round(few["seek"], 1),
        "passSamples": arena["count"],
        "passSeconds": round(arena["count"] / sweep4k),
        "oneByOneMinutes": round(arena["count"] / speed(arena, "seek") / 60),
        "timesFaster4k": round(sweep4k / speed(arena, "seek")),
        "timesFaster1080p": round(speed(court, "sweep") / speed(court, "seek")),
        "nearPairs": round(100 * pool["near_pairs"], 1),
        "nearPairsTrueShuffle": round(100 * shuffle["true_random"], 1),
        "pool": arena["pool"],
        "peakGb": round(pool["peak_bytes"] / 1e9, 1),
        "processGb": round(max(r["peak_memory_bytes"] for r in arena["runs"]["sweep"]) / 1e9, 1),
        "seekMb": round(a["seek"]["bytes_per_sample"] / 1e6),
        "sweepMb": round(a["sweep"]["bytes_per_sample"] / 1e6, 1),
        "jpegSize": round(jpeg_size, 1),
        "gop10Size": round(by_gop[10]["bytes"] / copies["original_bytes"], 2),
    }
    summary = {
        "machine": court["machine"], "sample": court["sample"], "facts": facts,
        "rigs": [
            {"title": "36 cameras around a full arena, 4K",
             "detail": f"{arena['rig']['moments'] / arena['rig']['fps']:.0f} seconds, a keyframe every 2 seconds, "
                       f"{arena['count']:,} samples in a full pass",
             "rows": originals(arena)},
            {"title": "34 cameras on one half of the court, 1080p",
             "detail": f"{court['rig']['moments'] / court['rig']['fps']:.0f} seconds, one keyframe at the start of "
                       f"each file, {court['count']:,} samples in a full pass",
             "rows": rows},
        ],
    }
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    readme = RESULTS.parents[1] / "README.md"
    text = fill(readme.read_text(), "results", readme_tables(summary["rigs"]))
    readme.write_text(fill(text, "shuffle", shuffle_table(shuffle)))
    for rig in summary["rigs"]:
        print(f"\n{rig['title']} ({rig['detail']})")
        for r in rig["rows"]:
            print(f"  {r['label']:28s} {r['detail']:38s} {r['bytes'] / 1e9:6.2f} GB {r['decodedPerView']:7.1f} "
                  f"{r['samplesPerSecond']:8.2f}/s")
    print(json.dumps(facts, indent=1))


if __name__ == "__main__":
    main()
