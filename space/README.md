---
title: accent-id
emoji: 🗣️
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: 6.33.0
python_version: "3.11"
app_file: app.py
pinned: false
license: cc-by-nc-sa-4.0
short_description: Guess a speaker's native language from English speech
preload_from_hub:
  - microsoft/wavlm-base-plus
---

# accent-id

A research prototype that guesses a speaker's native language (L1) and regional variety from about
30 seconds of English speech, and lists the closest reference speakers of the
[Speech Accent Archive](https://accent.gmu.edu).

The app runs a frozen WavLM-base-plus encoder (layer 6) with cosine nearest-neighbour voting over
2,134 reference speakers. In speaker-disjoint 5-fold cross-validation over 29 L1s, the correct L1 is
ranked first for 61% of speakers (always guessing English: 36%). Regional varieties are close to a guess.

**Licence.** The reference data come from the Speech Accent Archive (Weinberger, S. 2013, George Mason
University) under CC BY-NC-SA 4.0, and this Space inherits that licence. Non-commercial use only.
The encoder is [microsoft/wavlm-base-plus](https://huggingface.co/microsoft/wavlm-base-plus).
Voice activity detection uses Silero VAD (MIT).

**Privacy.** Uploaded and recorded audio is used only to compute the result. The app does not store it,
and Gradio's temporary files are deleted within an hour.

Demo page: [alfonsosantiago.me/accentID](https://alfonsosantiago.me/accentID/) ·
Code: [github.com/alfonsostg/accent-id](https://github.com/alfonsostg/accent-id)
