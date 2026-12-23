---
name: Tichu
description: Real cards on a wooden table
approved: 2026-12-23, by Q (round 5)
---

# DESIGN: what the app looks like

The screen is a table of dark walnut with real cards on it. Two rules follow from that:

1. **Cards and names lie on the wood. Everything to read or answer is a sheet of white paper on the wood.** There is no third kind of surface: no panels, no boxes, no gradients.
2. **There are few colours.** The suits bring four. The app itself adds one, ochre, for the main button and for the name of the player at turn.

Placement, states and motion are in [EXPERIENCE.md](EXPERIENCE.md). The approved pictures are the `.webp` files beside this file. Where a picture and the text differ, the text counts.

## Colours

| Name | Value | Use |
|---|---|---|
| wood | `#5a4638` | the table: grain and three joints on this ground |
| onWood | `#f4eee4` | text and outlines on the wood |
| paper | `#fdfcf8` | cards and sheets |
| ink | `#23262b` | text on paper and on ochre, the giver strip |
| ochre | `#cfa53a` | main button, name of the player at turn, ground of the special cards |
| ochreDark | `#a97f1f` | card back, chosen radio |
| wishText | `#e9c25c` | the open wish, on the wood |
| ownHand | `#eed9a0` | cards of the own hand in "What is still out?" |
| line | `#d9d5c8` | lines in a table on paper |
| jade | `#2c6e55` | suit |
| sword | `#2b2d33` | suit |
| pagoda | `#35648f` | suit |
| star | `#a93c37` | suit |

At most one ochre button is on the screen, except for the Dragon question, where both answers are equal.

## Type

| Font | Use |
|---|---|
| Reggae One | the ranks on the cards, titles of sheets, and the words Tichu, Grand Tichu and Bomb |
| Alegreya Sans, 500 and 700 | everything else |

Text is 16 or larger on a phone 360 high. On a phone 320 high it is 14 or larger. The size on a card scales with the card. Both fonts are in the app (SIL Open Font License); the app loads none.

## Cards

- The card is 100 x 146 units with a corner of 8. All drawings use these units.
- Top left: the rank, and the suit under it. Both stay in view when another card covers the rest.
- Bottom right: the suit, for 2 to 10. A figure cut from paper in the one colour of the suit, for jack, queen and king. One large suit symbol, for the ace.
- The four special cards have a picture on an ochre field: a bird over the 1, a hound with a collar, a red phoenix on a branch, a green dragon that climbs out of the clouds.
- The back is dark ochre with the four suit symbols in rows.
- The drawings are our own. Do not trace or copy the art of the publisher.
- A card that cannot be played is darker and less coloured. It stays opaque.
- A card has a soft shadow and no other effect.

## Buttons

| Kind | Look | Use |
|---|---|---|
| main | ochre, ink text | the usual next step |
| other | outline 1.8, no fill | every other step |
| off | as "other", at 55 % opacity | a step that is not possible yet |

A button is 44 high with a corner of 6. "Tichu" and "Grand Tichu" are set in Reggae One.

## Sheets

White paper, corner 4, one shadow. The title is at the top left in Reggae One; a sheet that only shows something has a cross at the top right. The table behind a sheet that asks something is darker. Tables on paper have thin lines between the rows and a thick line above the total.

## Not like this

- No marker, frame or glow on the play to beat. Its place on top of the pile says it.
- No coloured chips, badges or icons next to words.
- No second accent colour, also not for errors.
