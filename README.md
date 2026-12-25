# Christmas Fireplace Room Animation

Full-screen responsive **3×3 phosphor dot-matrix** procedural Christmas living room animation — built both as a **zero-dependency browser web app** (`public/index.html`, hosted on Vercel) and a **Python desktop app** (`christmas_room_animation.py`).

## Features

- **Procedural Cozy Fireplace Room:** Stone chimney breast, brick firebox with turbulent hearth flames, mantel, lanterns, candles, crimson-bow wreath, pine garland, swaying snowflake stockings with tucked candy cane, 7-tier decorated tree with presents & star topper, little potted tree, curled breathing tabby cat, steaming cocoa mug, and a 6-pane moonlit winter window.
- **Winter Frost Lighting & Greeting:** Over `370` frosted crystal lights ignite in sequence across the `20.2s` loop, culminating in an animated glowing frosted **"MERRY CHRISTMAS"** dot-matrix greeting over the hearth rug.
- **Always-Active Atmosphere:** Northern Lights **Aurora Borealis** ribbons and swirling **Blizzard** snowstorm outside the frosted window panes, floating icy-cyan **Fireflies**, and sparkling **Winter Frost** crystal glints across the tree, wreath, and garland — displayed full-screen edge-to-edge with zero bottom control clutter.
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
| `N` / `R` | Jump to Finale / Replay sequence from dark |
| `Esc` / `Q` | Quit (desktop app) |
