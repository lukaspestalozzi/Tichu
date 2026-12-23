---
title: 'The app has its own cards on a wooden table'
type: feature
ticket: '1'
created: '2026-12-23'
status: built
baseline_revision: '5d830445cb6e4725d1179479ce9a00e3c7c18d2d'
route: full
route_source: auto
risk: low
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/DESIGN.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/design/EXPERIENCE.md
  - _bmad-output/initiative-tichu-app/tickets/epic-ui-overhaul/tickets/story-the-app-has-its-own-cards-on-a-wooden-table.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E05-REQ-21, E05-REQ-22, E05-REQ-23, E05-REQ-24, INV-3, INV-7

**Problem:** The cards are plain letters on white, and the screens have the default look of Material with a green seed colour.

**Approach:** The approved drawings become Dart data, and one painter draws them. One file holds the colours, the fonts, a theme for the wood and a theme for paper; every screen uses them. The approval is Q's "build now" of 2026-12-23 on the round-5 screens.

## Boundaries & Constraints

**Always:** The widget keys, the texts and what a tap does stay. The rank of a covered card stays readable. A dark card stays opaque. The fonts and their licences are in the app.

**Never:** No new place for a seat, the trick or a button (stories 2 and 3). No new sheets for tricks and scores (story 5). No new home screen or choice of the bots (story 6). No new package. No change to the engine, the bots, the table or the controller.

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior |
|----|----------|--------------|---------------------------|
| E05-REQ-21 | Every card | The 56 cards | Each drawing parses; figure on J, Q, K; picture on the 4 special cards; suit symbol else |
| E05-REQ-21 | Covered 10 | 40 % of the card in view | Both digits lie in the visible part |
| E05-REQ-21 | Large font of the phone | Text scale 2 | The rank does not grow: a card is a picture |
| E05-REQ-22 | Dialogs, menus, panels | English and German, 800 x 360 and 568 x 320 | Ink on paper; light text on wood; nothing overflows |
| E05-REQ-23 | Licence page | `LicenseRegistry` | One entry for each font |

</frozen-after-approval>

## Code Map

- `app/lib/match/card_art.dart` (new) -- the drawings as data, written by `export_dart.py` in the project folder `ui-overhaul/round-5/src`
- `app/lib/match/card_face.dart` -- `CardFace`, `SuitPainter`, `suitColor`; keep the size of 52 x 76 and the API
- `app/lib/look.dart` (new) -- colours, 2 themes, `Wood`, `OnPaper`, font licences
- `app/lib/app.dart`, `home_screen.dart`, `level_screen.dart`, `match/*.dart` -- use the look
- `app/pubspec.yaml`, `app/assets/` -- fonts cut down to Latin, the wood as one picture

## Tasks & Acceptance

- [x] Card drawings and painter, with a test for each card
- [x] Look: colours, fonts, themes, licences
- [x] Every screen on wood and paper; layout tests with the fonts of the app
- [x] Rendered images looked at, EN and DE, large and small phone

## Design Notes

- The mark on the received cards (E01-REQ-45) is now the giver strip alone. The strip is there for at least as long as the mark was, and the approved picture shows no coloured frame.
- The wood is a picture of 13 kB. A painter would have to imitate the noise of the drawing.

- `CardBack` has no place on a screen yet: story 2 shows it at the seats.

## Review triage

Quick review, 10 findings. Fixed: the pale rank of a played card, hidden tap feedback on the wood, the rank on a dark card a little lighter, Reggae One on the Tichu buttons, two colours outside `look.dart`, a wrong comment in the pubspec, and a test that ties each card to its drawing. Left for story 6, which replaces the level cards and their menus: the chosen radio on a marked card (2.6:1) and the weak highlight in the menu of the target points. The licence test does not see the call in `main.dart`: `main` has no test.

## Verification

- `flutter analyze`; `flutter test` in `app`
