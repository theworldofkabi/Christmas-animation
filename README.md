# Christmas Fireplace Room Animation

Full-screen responsive **3×3 phosphor dot-matrix** procedural Christmas living room animation — built both as a **zero-dependency browser web app** (`public/index.html`, hosted on Vercel) and a **Python desktop app** (`christmas_room_animation.py`).

## Features

- **Procedural Cozy Fireplace Room:** Stone chimney breast, brick firebox with turbulent hearth flames, mantel, lanterns, candles, crimson-bow wreath, pine garland, swaying snowflake stockings with tucked candy cane, 7-tier decorated tree with presents & star topper, little potted tree, curled breathing tabby cat, steaming cocoa mug, and a 6-pane moonlit winter window.
- **Two Alternating Animation Cycles (Zero UI Clutter):**
  - **Cycle 1 (`0s – 20.2s`):** Northern Lights **Aurora Borealis**, swirling **Blizzard** snowstorm, icy-cyan **Fireflies**, and **Winter Frost** crystal bulbs, frost crystals, cozy ember flames, and frosted **MERRY CHRISTMAS** greeting.
  - **Cycle 2 (`20.2s – 40.4s`):** **Santa's sleigh & reindeer** gliding across the winter sky with stardust trail, **Candy Cane** alternating red & peppermint-white bulbs and greeting, **Golden Wave** cascading light motion with warm gold ambiance & drifting golden stardust sparkles, and vivid cobalt **Blue Fire** in the hearth — before looping seamlessly back to Cycle 1.
- **Pure Synthesized Christmas Music:** Built-in stereo chime, celesta, harp arpeggio, and warm string synthesis with zero external audio assets required.

## Run in Browser / Vercel

Open `public/index.html` or deploy the repository directly on Vercel (`vercel.json` serves `public/index.html` as a static site with zero build step required). Tap/click anywhere once to enable Christmas music if browser autoplay is paused.

## Run Desktop Python Version

```bash
pip install -r requirements-desktop.txt
python christmas_room_animation.py
```

## Playback Keys

| Input | Action |
|---|---|
| `Click / Tap` | Start or resume pure synthesized Christmas music in the browser |
| `Space` | Pause or resume playback |
| `M` | Mute or unmute Christmas music |
| `N` / `R` | Jump to Finale / Replay from Cycle 1 start |
| `Esc` / `Q` | Quit (desktop app) |
