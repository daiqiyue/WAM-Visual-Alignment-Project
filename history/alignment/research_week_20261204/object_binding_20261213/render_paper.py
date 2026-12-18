"""Render the working manuscript and figures as a standalone local PDF."""
from argparse import ArgumentParser
from base64 import b64encode
from html import escape
from pathlib import Path
from os import environ
from subprocess import run
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import mistune

ROOT = Path(__file__).resolve().parent
FORMULA = (
    '<math display="inline"><mi>λ</mi><mo>⋅</mo><mi>softplus</mi><mo>(</mo>'
    '<msub><mi>s</mi><mi>r</mi></msub><mo>(</mo><msub><mi>x</mi><mi>n</mi></msub><mo>)</mo>'
    '<mo>−</mo><msub><mi>s</mi><mi>r</mi></msub><mo>(</mo><msub><mi>x</mi><mi>p</mi></msub><mo>)</mo>'
    '<mo>)</mo></math>'
)
STYLE = """
@page { size: Letter; margin: 0.67in 0.75in; }
body { margin: 0; font: 11pt/1.42 "Liberation Serif", Georgia, serif; color: #172333; }
h1, h2, h3 { color: #162a3f; break-after: avoid; }
h1 { font-size: 24pt; line-height: 1.06; margin: 0 0 9pt; letter-spacing: -.35pt; }
h2 { font-size: 15pt; margin: 16pt 0 5pt; }
h3 { font-size: 12pt; margin: 10pt 0 5pt; }
p { margin: 0 0 8pt; orphans: 3; widows: 3; }
a { color: #245078; text-decoration: none; }
code { font-family: "Liberation Mono", monospace; font-size: 9pt; }
table { border-collapse: collapse; width: 100%; font-size: 9pt; margin: 8pt 0 12pt; }
tr { break-inside: avoid; }
thead { display: table-header-group; }
th, td { text-align: left; vertical-align: top; padding: 4.5pt 5pt; border-bottom: 1px solid #cdd7df; }
th { background: #edf3f6; }
figure { break-inside: avoid; margin: 12pt 0; }
figure img { width: 100%; height: auto; }
figcaption { font-size: 9pt; margin-top: 5pt; }
"""


class LocalLinks(mistune.Renderer):
    def link(self, url, title, text):
        if not urlparse(url).scheme and not url.startswith("#"):
            filename, marker, fragment = url.partition("#")
            url = (ROOT/filename).resolve().as_uri() + (marker+fragment if marker else "")
        return super().link(url,title,text)


def figure(path, description):
    data = b64encode((ROOT/path).read_bytes()).decode("ascii")
    return (f'<figure><img src="data:image/png;base64,{data}" alt="{escape(description)}">'
            f'<figcaption>{escape(description)}</figcaption></figure>')


def export(path):
    text = (ROOT/"paper_draft.md").read_text()
    text = text.replace(r"$\lambda\,\mathrm{softplus}(s_r(x_n)-s_r(x_p))$", FORMULA)
    for source,html in (
        ("$s_r(x)$","<i>s</i><sub>r</sub>(<i>x</i>)"),
        ("$x_p$","<i>x</i><sub>p</sub>"),
        ("$x_n$","<i>x</i><sub>n</sub>"),
        ("$r$","<i>r</i>"),
        ("$x$","<i>x</i>"),
    ):
        text = text.replace(source,html)
    markdown = mistune.Markdown(renderer=LocalLinks(escape=False))
    body = markdown(text)
    main_figure = ROOT/"contact_deadline/deadline_results_publication.png"
    if not main_figure.exists():
        main_figure = ROOT/"contact_deadline/deadline_results.png"
    figure_number = 1
    if main_figure.exists():
        key = "<p>The clean data contain"
        assert body.count(key)==1
        body = body.replace(
            key,
            figure(main_figure.relative_to(ROOT),
                   "Figure 1. Fixed opening-deadline receiver comparison in the exposed development panel.")+key,
            1,
        )
        figure_number = 2
    figures = "".join([
        figure("localization_precision.png",
               f"Figure {figure_number}. Held-out localization versus matching contrast controls."),
        figure("xyz_oracle/cup_release_replay.png",
               f"Figure {figure_number+1}. Fixed-time cup placement with and without a downward correction."),
        figure("contact_deadline/clean_phase_censoring.png",
               f"Figure {figure_number+2}. Terminal detachment evidence in the original clean training recordings."),
    ])
    continuation = ROOT/"contact_deadline/native_panel/continuation_success.png"
    if continuation.exists():
        figures += figure(continuation.relative_to(ROOT),
                          f"Figure {figure_number+3}. Whole-task success in the paired frozen-policy development comparison.")
    phase_visual = ROOT/"contact_deadline/visual_phase_clean.png"
    if phase_visual.exists():
        figures += figure(phase_visual.relative_to(ROOT),
                          f"Figure {figure_number+4}. Independent clean validation of the visual phase readouts. Each marker represents one training seed.")
    learned_handoff = ROOT/"learned_handoff/learned_handoff.png"
    if learned_handoff.exists():
        figures += figure(learned_handoff.relative_to(ROOT),
                          f"Figure {figure_number+5}. Paired visual and proprioceptive gates on the exposed two-task continuation panel. Lower Brier is better.")
        figure_number += 1
    placement_margin = ROOT/"pose_matched/placement_margin.png"
    if placement_margin.exists():
        figures += figure(placement_margin.relative_to(ROOT),
                          f"Figure {figure_number+5}. Clean pre-opening receiver decisions on 160 windows from 53 held-out episodes. Each marker is one fitted seed.")
    page = f'<!doctype html><html lang="en"><meta charset="utf-8"><title>Object location supervision</title><style>{STYLE}</style><body>{body}<h2>Supplementary figures</h2>{figures}</body></html>'
    with TemporaryDirectory(prefix="cosmos-paper-") as tmp:
        root = Path(tmp)
        markup = root/"paper.html"
        markup.write_text(page)
        run(["google-chrome","--headless","--disable-gpu","--no-sandbox","--disable-dev-shm-usage",
             "--disable-background-networking","--host-resolver-rules=MAP * ~NOTFOUND",
             "--no-pdf-header-footer","--no-default-browser-check",
             "--no-first-run",f"--user-data-dir={root/'browser'}",f"--print-to-pdf={path.resolve()}",
             markup.as_uri()],check=True,capture_output=True,timeout=90,
            env={**environ,"XDG_DATA_HOME":str(root/"data"),"XDG_CONFIG_HOME":str(root/"config"),
                 "XDG_CACHE_HOME":str(root/"cache")})


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT/"paper_draft.pdf")
    options = parser.parse_args()
    export(options.out)
