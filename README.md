# Christmas Fireplace Room Animation

Interactive **240×290** (`720×870` via `3×3` phosphor dot shader) procedural Christmas living room animation — built both as a **zero-dependency browser web app** (`index.html`, ready for static hosting on Vercel) and a **Python desktop app** (`christmas_room_animation.py`).

## Features

- **Procedural Cozy Fireplace Room:** Stone chimney breast, brick firebox with turbulent hearth flames, mantel, lanterns, candles, crimson-bow wreath, pine garland, swaying snowflake stockings with tucked candy cane, 7-tier decorated tree with presents & golden star topper, little potted tree, curled breathing tabby cat, steaming cocoa mug, and a 6-pane moonlit winter window.
- **Sequential Lighting Choreography & Greeting:** Over `370` lights ignite in order across the `20.2s` loop, culminating in an animated glowing **"MERRY CHRISTMAS"** dot-matrix greeting over the hearth rug.
- **Sky & Weather Effects:** Drifting winter snowfall, optional swirling blizzard, Northern Lights Aurora Borealis ribbons, shooting stars, outdoor window fireworks bursts, and Santa's sleigh flyby across the night sky.
- **Multiple Palettes, Dance Patterns & Interactions:** Switch between `Classic Gold`, `Festival Multicolor`, `Winter Frost`, and `Candy Cane` themes, four light animation patterns, four hearth flame colors, midnight dimmer mode, indoor fireflies, and click/drag sparkle trails.
- **Pure Synthesized Christmas Music:** Built-in stereo chime, celesta, harp arpeggio, and warm string synthesis with zero external audio assets required.

## Run in Browser / Vercel

Open `public/index.html` or deploy the repository directly on Vercel (`vercel.json` serves `public/index.html` as a static site with zero build step required).

## Run Desktop Python Version

```bash
pip install -r requirements-desktop.txt
python christmas_room_animation.py
```

## Controls

| Input | Action |
|---|---|
| `C` or `1`–`4` | Cycle / select lighting themes (`Classic Gold`, `Festival Multicolor`, `Winter Frost`, `Candy Cane`) |
| `I` | Toggle `Winter Frost` crystal theme directly |
| `L` | Cycle fairy-light dance patterns (`Steady Twinkle`, `Golden Wave`, `Sparkle Chase`, `Cozy Breathe`) |
| `B` | Cycle hearth fire modes (`Cozy Ember`, `Mystic Cobalt`, `Emerald Magic`, `Phoenix Prism`) |
| `F` | Stoke the fireplace flames & burst embers |
| `S` | Toggle gentle snow / winter blizzard |
| `A` | Toggle Northern Lights Aurora Borealis |
| `G` | Trigger Santa's sleigh & reindeer flyby |
| `K` | Launch outdoor window fireworks |
| `E` | Toggle indoor floating fireflies |
| `D` | Toggle Midnight Nightlight Dimmer |
| `W` | Trigger Christmas Eve Wish finale |
| `N` / `R` | Jump to Cozy Finale / Replay sequence from dark |
| `Space` / `M` | Pause or resume / Mute or unmute music |
| `H` or `?` / `/` | Show temporary shortcut overlay |
| **Mouse Click / Drag** | Click fireplace, window, cat, presents, or drag anywhere for sparkle trails |
