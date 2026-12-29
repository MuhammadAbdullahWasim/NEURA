# Design variants

The web app ships with five looks. All five stay in the code, so going back
to one you prefer is a setting, not a rewrite.

| Variant | Idea | Stylesheet |
|---|---|---|
| `studio` (default) | A polished product look: Geist type, white cards with soft shadows, and one signature element, a deep-navy "scanner room" hero where the live 3D brain sits under a cobalt glow | `themes/studio.css` |
| `original` | The look of the submitted project: Inter, blue accent, animated network background | `flask_app/static/css/style.css` only |
| `clinical` | Calm hospital software. Teal, Figtree and Noto Sans, 44 px touch targets, strong focus rings | `themes/clinical.css` |
| `reading-room` | A radiology workstation: mid-dark neutral greys so the scan's grey levels read correctly, no colour except the tumor labels | `themes/reading-room.css` |
| `research` | The project as a paper: one reading column, Crimson Pro headings, Source Sans 3 text, booktabs tables, captioned figures | `themes/research.css` |

## Switch between them

- Preview any page in another look by adding `?theme=research` (or `studio`,
  `original`, `clinical`, `reading-room`) to the URL. The choice is remembered in a cookie.
- Set the default for everyone with `NEURA_THEME=reading-room` (or any other name) in `.env`.
- Each variant also has a dark mode (the sun and moon button), except
  `reading-room`, which is dark by design.

## Screenshots

Each folder holds the same pages taken at 1440 x 900 (and 390 x 844 for
`_mobile`): the home page, the progress page, a results page with the 3D
viewer, About and Help. The `compare_*.png` sheets put the variants side
by side.

| Page | Side by side |
|---|---|
| Home | ![](compare_home.png) |
| Results with the 3D viewer | ![](compare_results.png) |
| Model comparison | ![](compare_compare.png) |
| Progress | ![](compare_progress.png) |
| About | ![](compare_about.png) |
| Mobile home | ![](compare_home_mobile.png) |

## Add a new look

The tumor label colours are the same in every variant, so a result never
changes meaning with the theme.

To make a new variant, copy one of the theme files, change its variables, add
its name to `UI_THEMES` in `config.py` and its fonts to `THEME_FONTS` in
`flask_app/app.py`.
