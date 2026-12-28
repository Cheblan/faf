# Third-Party Fonts

This directory tracks font assets and attribution notices used by `faf`.

## Google Sans (`google-sans/`)

- **Files:**
  - `GoogleSans[GRAD,opsz,wght].ttf` (variable: `opsz` 17–18, `wght` 400–700, `GRAD` −50–200)
  - `GoogleSans-Italic[GRAD,opsz,wght].ttf`
  - `OFL.txt` — SIL Open Font License, Version 1.1 (no Reserved Font Names)
  - `TRADEMARKS.md` — Google LLC trademark notice
- **Version:** `14.000` (upstream commit `5c8f512c5` in `googlefonts/googlesans`)
- **Upstream:**
  - https://fonts.google.com/specimen/Google+Sans
  - https://github.com/google/fonts/tree/main/ofl/googlesans
  - https://github.com/googlefonts/googlesans
- **License:** SIL Open Font License, Version 1.1 (`OFL-1.1`) — compatible with `AGPL-3.0` as an aggregated asset.
- **Usage:** Used for generating README/docs SVG banners (text converted to `<path>` outlines for consistent cross-platform rendering on GitHub). Keep `OFL.txt` and `TRADEMARKS.md` alongside the font files.

## Roboto Flex (`webui/frontend`)

- **Package:** `@fontsource-variable/roboto-flex` (`^5.3.2` in [`webui/frontend/package.json`](../../webui/frontend/package.json), pinned in `package-lock.json`)
- **Upstream:** https://fonts.google.com/specimen/Roboto+Flex · https://github.com/fontsource/fontsource
- **Authors:** Font Bureau / David Berlow (commissioned by Google)
- **License:** SIL Open Font License, Version 1.1 (`OFL-1.1`)
