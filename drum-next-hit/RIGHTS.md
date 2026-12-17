# Rights and attribution

## Data: Groove MIDI Dataset (CC BY 4.0)

This work uses the Groove MIDI Dataset v1.0.0 (MIDI only) from Google Magenta, made available
by Google LLC under the Creative Commons Attribution 4.0 International (CC BY 4.0) license.

> Jon Gillick, Adam Roberts, Jesse Engel, Douglas Eck, and David Bamman.
> "Learning to Groove with Inverse Sequence Transformations."
> International Conference on Machine Learning (ICML), 2019.
> Dataset: the Groove MIDI Dataset page on the Google Magenta website.

- License: Creative Commons Attribution 4.0 International (CC BY 4.0), published by Creative Commons.
- File used: `groove-v1.0.0-midionly.zip` (3,260,318 bytes, sha256
  `651cbc524ffb891be1a3e46d89dc82a1cecb09a57c748c7b45b844c4841dcc1e`, the value on the dataset
  page), downloaded 2026-12-17 from the download link on the dataset page.
- Changes we made: we read the MIDI files' note onsets (time, velocity, and drum, mapped to the
  dataset's 9 drum classes) and turned them into lists of hits (notes starting within 20 ms of
  the first one form one hit; `src/events.py`), split the drummers into a build set and a test
  set (`src/split.py`), and trained a model on the build set. We do not change or redistribute
  the MIDI files themselves, and this folder does not contain the hit lists made from them.
  The split is published as lists of the dataset's file names (`split/`).
- The model weights (`out/model/weights.json`) were trained on this data. Whether trained weights
  count as adapted material under CC BY 4.0 is not settled; we give this attribution with them
  either way.
- The license comes with its own disclaimer of warranties (section 5 of CC BY 4.0). Google and
  the dataset's authors do not endorse this work.

## Our code and the synthetic example

The code in this folder and the synthetic example (`examples/synthetic_groove.json`, written by
`examples/make_synthetic.py`, not from the dataset) are ours and are released under the MIT
License, the `LICENSE` file at the top of this repository.
