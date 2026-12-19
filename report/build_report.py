"""Build the final report as a PDF with Chrome or Edge. Result tables are read from the evaluation files.

    python report/build_report.py --repo https://github.com/you/project-nexus --author "Your Name"
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
import tempfile
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUTS, SHOTS = ROOT / "samples" / "outputs", ROOT / "samples" / "screenshots"
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/usr/bin/google-chrome", "/usr/bin/chromium",
]


def load(name: str) -> dict:
    return json.loads((OUTPUTS / name).read_text(encoding="utf-8"))


def table(head: list[str], rows: list[list[str]], cls: str = "") -> str:
    """Cells are trusted HTML written in this file, or escaped by the caller."""
    return (f"<table class='{cls}'><thead><tr>{''.join(f'<th>{h}</th>' for h in head)}</tr></thead><tbody>"
            + "".join(f"<tr>{''.join(f'<td>{c}</td>' for c in r)}</tr>" for r in rows) + "</tbody></table>")


def figure(name: str, caption: str, crop: int | None = None) -> str:
    data = base64.b64encode((SHOTS / name).read_bytes()).decode()
    style = f" style='height:{crop}mm;object-fit:cover;object-position:top'" if crop else ""
    return f"<figure><img src='data:image/png;base64,{data}' alt='{escape(caption)}'{style}><figcaption>{caption}</figcaption></figure>"


def verdict(v: str | None) -> str:
    return f"<span class='v {v or 'none'}'>{v or 'screened out'}</span>"


def scenario_rows(rules: dict, model: dict) -> list[list[str]]:
    by = {s["ticker"]: s for s in model["scenarios"]}
    rows = []
    for s in rules["scenarios"]:
        m = by[s["ticker"]]
        rows.append([f"<b>{s['ticker']}</b>", escape(s["scenario"]), verdict(s["expected"]), verdict(s["actual"]),
                     verdict(m["actual"]) + ("" if m["passed"] else " <b class='miss'>miss</b>"), "yes" if m["llm_invoked"] else "no"])
    return rows


def build(repo: str | None, author: str | None) -> str:
    rules, model = load("evaluation_report.json"), load("evaluation_nemotron_4b.json")
    asked = [s for s in model["scenarios"] if s["llm_invoked"]]
    right = sum(s["passed"] for s in asked)
    metrics = model["metrics"]
    link = (f"<a href='{escape(repo)}'>{escape(repo)}</a>" if repo else
            "<span class='todo'>[Add your public GitHub link here]</span>")
    parts = {
        "css": CSS, "link": link, "author": escape(author) if author else "", "by": f"<p class='by'>{escape(author)}</p>" if author else "",
        "n": len(model["scenarios"]), "model_pass": model["scenarios_passed"], "rules_pass": rules["scenarios_passed"],
        "asked": len(asked), "right": right,
        "faults": f"{rules['faults_passed']} of {len(rules['faults'])}",
        "scenarios": table(["Stock", "Scenario", "Expected", "Rules", "Nemotron 4B", "Model used"], scenario_rows(rules, model), "compact"),
        "fault_table": table(["Injected fault", "Outcome", "Caught at", "Alerts sent"], [
            [escape(f["fault"]).capitalize(), verdict(f["verdict"]), escape(str(f["stage"])).replace("_", " "), str(f["alerts_sent"])]
            for f in rules["faults"]], "compact"),
        "audit": f"{metrics['groundedness']['citation_audit_pass_rate']:.0%}",
        "contested": f"{metrics['debate']['contested_rate']:.0%}",
        "escalated": f"{metrics['escalation']['escalation_rate']:.0%}",
        "p95": f"{metrics['latency']['p95_seconds'] / 60:.1f} minutes",
        "model_faults": str(metrics["fallbacks"]["faults"]),
        "fig_results": figure("3-results-keep.png", "Figure 2. Results screen: the verdict, the plan calculated by code, and the price chart. Analysis by Nemotron 4B on synthetic data.", 110),
        "fig_decide": figure("4-decide.png", "Figure 3. Decide screen: what is at stake, the reason, the time left and guidance for the person deciding.", 103),
        "fig_track": figure("5-track-instant-rules.png", "Figure 4. Track screen two simulated weeks later: alerts that need a response, open positions and the decision journal. This run used the rule-based stand-in."),
    }
    text = (Path(__file__).parent / "report.html").read_text(encoding="utf-8")
    for key, value in parts.items():
        text = text.replace("{{" + key + "}}", str(value))
    assert "{{" not in text, "unfilled placeholder: " + text[text.index("{{"):][:60]
    return text


CSS = (Path(__file__).parent / "report.css").read_text(encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", help="public GitHub address")
    parser.add_argument("--author", help="name for the title page")
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "Project-Nexus-Final-Report.pdf")
    args = parser.parse_args()
    if args.repo and not args.repo.startswith("https://"):
        parser.error("--repo must start with https://")
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    if not browser:
        raise SystemExit("Chrome or Edge is needed to create the PDF")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        page = Path(tmp) / "report.html"
        page.write_text(build(args.repo, args.author), encoding="utf-8")
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp}/profile",
                        "--no-pdf-header-footer", f"--print-to-pdf={args.out.resolve()}", page.as_uri()],
                       check=True, capture_output=True, timeout=120)
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
