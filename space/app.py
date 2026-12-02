"""accent-id demo: Gradio app for a Hugging Face Space.

Runs the same front end, encoder and fitted model as `accent-id predict`.
Build the Space folder with `python space/build.py`.
"""

from __future__ import annotations

import html
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import gradio as gr
import torch

from accent_id.audio import AudioError
from accent_id.config import load_config
from accent_id.encoders import load_encoder
from accent_id.labels import Geography, pretty_words, pretty_zone
from accent_id.predict import load_model, predict_file

torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))

ROOT = Path(__file__).resolve().parent
CFG = load_config()
MODEL = load_model(ROOT / "models" / "wavlm-base-plus-L6")
ENCODER = load_encoder(MODEL.encoder, CFG, device="cpu")
GEO = Geography.from_yaml(CFG["labels"]["zones_file"])
SEX = {"male": "M", "female": "F"}


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def bar_row(rank: int, label: str, p: float, extra: str = "") -> str:
    return (
        f'<div class="aid-row"><span class="aid-lab">{rank}. {esc(label)}</span>'
        f'<span class="aid-bar"><span style="width:{max(1.0, 100 * p):.0f}%"></span></span>'
        f'<span class="aid-p">{p:.2f}</span>{extra}</div>'
    )


def render(res: dict) -> str:
    out = ['<div class="aid">']
    for w in res["warnings"]:
        out.append(f'<p class="aid-warn">{esc(w)}</p>')

    conf = res["confidence"]
    ok = conf["status"] == "ok"
    out.append(
        f'<p class="aid-meta">{res["speech_s"]:.1f} s of speech analysed in {res["windows"]["n"]} windows · '
        f'<span class="aid-badge {"aid-ok" if ok else "aid-unc"}">{"Confidence OK" if ok else "Uncertain"}</span></p>'
    )

    out.append("<h3>Native language (L1)</h3>")
    for i, item in enumerate(res["l1"], 1):
        out.append(bar_row(i, pretty_words(item["label"]), item["p"]))

    v = res["variety"]
    l1 = pretty_words(v["given_l1"])
    out.append(f"<h3>Regional variety, if the L1 is {esc(l1)}</h3>")
    if v["status"] == "ok":
        for i, it in enumerate(v["items"], 1):
            name = pretty_zone(it["label"], GEO, v["given_l1"])
            out.append(bar_row(i, name, it["p"], f'<span class="aid-n">{it["n"]} ref. speakers</span>'))
    else:
        counts = ", ".join(f"{pretty_zone(k, GEO, v['given_l1'])} {n}" for k, n in list(v["counts"].items())[:6])
        out.append(f'<p class="aid-note">Not enough reference speakers to tell varieties of {esc(l1)} apart '
                   f'({esc(counts)}; at least two varieties need {CFG["labels"]["min_speakers_variety"]} speakers each).</p>')

    out.append("<h3>Closest reference speakers</h3>")
    out.append('<table class="aid-table"><thead><tr><th>Speaker</th><th>L1</th><th>Born in</th>'
               '<th>Sex</th><th>English from age</th><th>Similarity</th></tr></thead><tbody>')
    for nb in res["nearest"]:
        name = esc(nb["rec_id"])
        if nb.get("url"):
            name = f'<a href="{esc(nb["url"])}" target="_blank" rel="noopener noreferrer">{name} ↗</a>'
        onset = nb.get("age_onset")
        out.append(
            f"<tr><td>{name}</td><td>{esc(pretty_words(nb.get('l1')))}</td>"
            f"<td>{esc(pretty_words(nb.get('birthplace_raw') or nb.get('country') or ''))}</td>"
            f"<td>{SEX.get(nb.get('sex'), '?')}</td><td>{'' if onset is None else f'{onset:g}'}</td>"
            f"<td>{nb['cos']:.2f}</td></tr>"
        )
    out.append("</tbody></table>")
    out.append('<p class="aid-note">Click a speaker to hear their recording on the Speech Accent Archive.</p>')

    w = res["windows"]
    out.append(f'<p class="aid-meta">Window agreement: {w["agree"]} of {w["n"]} windows point to '
               f'{esc(pretty_words(w["label"]))}.</p>')
    if not ok:
        reasons = []
        if conf["top1_p"] < CFG["predict"]["min_top1_prob"]:
            reasons.append(f"The top score is {conf['top1_p']:.2f}, below the threshold of {CFG['predict']['min_top1_prob']}.")
        if conf["nn_distance"] > conf["ood_threshold"]:
            reasons.append("Your recording is farther from every reference speaker than 95% of the reference "
                           "recordings are from each other. A different text, microphone or room often causes this.")
        out.append('<ul class="aid-reasons">' + "".join(f"<li>{esc(r)}</li>" for r in reasons) + "</ul>")
    out.append("</div>")
    return "\n".join(out)


def analyse(path: str | None):
    if not path:
        return '<p class="aid-note">Record or upload a recording first.</p>', None
    try:
        res = predict_file(path, MODEL, ENCODER, CFG, top=5)
    except (ValueError, AudioError) as err:
        return f'<p class="aid-warn">{esc(err)}</p>', None
    return render(res), res


def analyse_button(path: str | None, mode: str):
    # "stopping": the click stopped a running recording. The stop_recording event
    # analyses the finished recording, so this click must not touch the outputs.
    if mode == "stopping":
        return gr.skip(), gr.skip()
    return analyse(path)


# Runs in the browser before analyse_button. If a recording is running (or paused),
# press the recorder's own Stop button instead of analysing the old value.
STOP_IF_RECORDING = """
(path, mode) => {
  const root = document.getElementById("aid-audio");
  const stop = root && [...root.querySelectorAll("button.stop-button, button.stop-button-paused")]
    .find((b) => b.offsetParent !== null);
  if (stop) { stop.click(); return [path, "stopping"]; }
  return [path, "run"];
}
"""


def stella_passage() -> str | None:
    """The paragraph every reference speaker read, shipped with the Space as a text file."""
    p = ROOT / "assets" / "reading-passage.txt"
    return p.read_text(encoding="utf-8").strip() if p.exists() else None


INTRO = """
# accent-id

Speak English for about 30 seconds, or upload a recording. The model guesses your native language (L1),
the regional variety where it has enough reference speakers, and lists the reference speakers whose
accents sound closest to yours.

Talk about anything you like. Between 20 and 60 seconds of speech works best. Below 10 seconds the
result is unreliable.
"""

ABOUT = """
**How it works.** Silence is removed, and the speech is cut into 6-second windows. A frozen
self-supervised speech model (WavLM-base-plus, layer 6) turns each window into a vector. The vectors are
compared with 2,134 speakers of the Speech Accent Archive, who all read the same English paragraph.
The scores are the weighted votes of the 10 most similar reference speakers. They are not calibrated
probabilities yet.

**How good it is.** In speaker-disjoint 5-fold cross-validation over 29 native languages, the correct
language was ranked first for 61% of speakers and among the first three for 75%. Always guessing English
would score 36%. Accuracy is much lower for languages with few reference speakers. The regional
variety is close to a guess. The Rioplatense group (Argentina and Uruguay), for example, has only
13 reference speakers.

**Known problems.** The reference speakers read a fixed text, while you speak freely. Voice and
microphone also pull the neighbours, so speakers of the same sex tend to come out as closest.
A result marked "Uncertain" should be read as exactly that. This is a research prototype.

**Privacy.** Your recording is processed on this Hugging Face Space only to compute the result. The app
does not keep it. Gradio's temporary copies are deleted within an hour.

**Credits.** Reference recordings and metadata: Weinberger, S. (2013), *Speech Accent Archive*, George
Mason University, [accent.gmu.edu](https://accent.gmu.edu), CC BY-NC-SA 4.0. Encoder:
[microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus). Voice activity detection:
Silero VAD (MIT). Non-commercial prototype by [Alfonso Santiago](https://alfonsosantiago.me).
"""

CSS = """
.aid-embedded #aid-intro { display: none; }
.aid h3 { margin: 18px 0 8px; font-size: 1.05rem; }
.aid-row { display: grid; grid-template-columns: minmax(150px, 220px) 1fr 44px auto; gap: 10px;
           align-items: center; margin: 4px 0; }
.aid-bar { height: 10px; border-radius: 5px; background: var(--background-fill-secondary); overflow: hidden; }
.aid-bar > span { display: block; height: 100%; background: var(--color-accent); border-radius: 5px; }
.aid-p { font-variant-numeric: tabular-nums; text-align: right; }
.aid-n { color: var(--body-text-color-subdued); font-size: .9em; white-space: nowrap; }
.aid-meta, .aid-note { color: var(--body-text-color-subdued); margin: 8px 0; }
.aid-warn { padding: 8px 12px; border-radius: 8px; border: 1px solid var(--border-color-primary);
            background: var(--background-fill-secondary); margin: 6px 0; }
.aid-badge { padding: 2px 8px; border-radius: 6px; font-weight: 600; }
.aid-ok { background: rgba(29, 158, 117, .15); color: #1D9E75; }
.aid-unc { background: rgba(214, 140, 0, .16); color: #b37400; }
.aid-table { width: 100%; border-collapse: collapse; font-size: .92em; }
.aid-table th, .aid-table td { text-align: left; padding: 5px 8px; border-bottom: 1px solid var(--border-color-primary); }
.aid-table a { color: var(--color-accent); white-space: nowrap; }
.aid-reasons { margin: 4px 0 0 18px; color: var(--body-text-color-subdued); }
@media (max-width: 600px) {
  .aid-row { grid-template-columns: 1fr 44px; }
  .aid-bar, .aid-n { grid-column: 1 / -1; }
  .aid-table th:nth-child(5), .aid-table td:nth-child(5) { display: none; }
}
"""

# Embedded in alfonsosantiago.me/accentID/ with ?embed=1: that page already shows the introduction.
HEAD = """<script>
if (new URLSearchParams(window.location.search).has("embed")) {
  document.documentElement.classList.add("aid-embedded");
}
</script>"""

THEME = gr.themes.Default(primary_hue="emerald", neutral_hue="slate", font=gr.themes.GoogleFont("Inter"))

with gr.Blocks(title="accent-id", analytics_enabled=False, delete_cache=(3600, 3600)) as demo:
    gr.Markdown(INTRO, elem_id="aid-intro")
    with gr.Row():
        with gr.Column(scale=2):
            audio = gr.Audio(sources=["microphone", "upload"], type="filepath", elem_id="aid-audio",
                             label="Your recording (record, or drop an audio file)")
            button = gr.Button("Analyse", variant="primary")
            mode = gr.Textbox(value="run", visible=False)
            passage = stella_passage()
            if passage:
                with gr.Accordion("Nothing to say? Read the Stella paragraph (optional)", open=False):
                    gr.Markdown(
                        "Every reference speaker in the archive read this paragraph. You can read it aloud, "
                        "or just talk about anything else.\n\n> " + passage +
                        "\n\n<small>Text: Speech Accent Archive, George Mason University, CC BY-NC-SA 4.0.</small>"
                    )
        with gr.Column(scale=3):
            result = gr.HTML('<p class="aid-note">The result appears here. A recording is analysed as soon '
                             'as you stop it.</p>')
    with gr.Accordion("Raw output (JSON)", open=False):
        raw = gr.JSON()
    with gr.Accordion("How it works, how good it is, privacy and credits", open=False):
        gr.Markdown(ABOUT)
    audio.stop_recording(analyse, inputs=audio, outputs=[result, raw])
    button.click(analyse_button, inputs=[audio, mode], outputs=[result, raw], js=STOP_IF_RECORDING)

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1).launch(theme=THEME, css=CSS, head=HEAD, max_file_size="25mb")
