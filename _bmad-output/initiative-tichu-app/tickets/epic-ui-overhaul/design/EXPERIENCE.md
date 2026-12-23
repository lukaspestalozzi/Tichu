---
name: Tichu
approved: 2026-12-23, by Q (round 5), with one change: "put the Bomb words close to the playing player"
---

# EXPERIENCE: what is where, and what happens

The look is in [DESIGN.md](DESIGN.md). Sizes are for 800 x 360 and, in brackets, for 568 x 320, the smallest phone. The app runs in landscape only.

## The table

| Place | What lies there |
|---|---|
| top left | the score "240 : 160" with the own team first, the round, the open wish |
| top right | Tricks, Scores, Menu |
| top centre | Partner |
| left and right, at 29 % of the height | Left and Right |
| centre | the trick |
| bottom | the hand, in one line |
| above the hand, right | Pass, Play |
| above the hand, left | Tichu, only while the player may still call it |
| beside the pile, below | the points in the trick |

A button never moves to another place. A place whose button makes no sense now is empty.

A seat shows its name, a small card back with the number of cards, its call, and one line of state: "passes", or the place in which it went out. The name of the seat at turn lies on ochre. The won tricks of a seat are a small pile of face-down cards beside the name. A tap on the name opens a small sheet: who plays there and what a bot may know (INV-2).

## The trick

- All plays lie in one loose pile, a little crooked.
- The play to beat is on top, in the middle, and larger (card 60 against 46). It lies a little towards its player.
- When a play is beaten, it slides back to its player. It covers part of the earlier play of that player, so the oldest is at the bottom. The rank of each card stays in view.
- The pile gets smaller when it does not fit. It never covers a name or a button.
- "passes" goes away at the next play.

## The hand

- One line, from low to high. The cards overlap when the line is full.
- The player can draw a card along the line to another place. The order stays until the round ends; a new card goes behind the next weaker one. The app does not save the order: after "Continue" the hand is sorted again.
- A selected card stands 13 higher.
- A card that fits no legal play with the selected cards is dark. The player can still tap it.
- When only one legal play holds the selected cards, the app selects the rest of it.
- After the exchange a dark strip at the foot of a card names the seat that gave it.

## Screens

| Screen | Picture | Behaviour |
|---|---|---|
| Home | 1-start | Continue is the main button and says where the match stands. With no saved match, New match is the main button. |
| Who sits where? | 1-start | One table: the four levels are rows, the three seats are columns. The search levels have their limits in the row. |
| First 8 cards | 2-deal | "No, show the rest" is the main button. |
| Exchange | 2-deal | The chosen card lies in front of the seat that gets it. A tap takes it back. "Give cards" is off until all three lie there. |
| First turn | 2-deal | The line in the middle says who leads and why. |
| Play | 3-play | see above |
| Dragon trick | 3-play | Two equal buttons, each on the side of its seat. The line below says how many points the trick has. |
| Before a Tichu call | 4-calls | A sheet with the 100 points to win or lose. |
| Wish | 4-calls | A sheet with 13 ranks and "No wish". |
| Phoenix | none | A sheet as for the wish, with the two readings. |
| Tricks | 5-look-up | Opens with the last trick. One button goes one trick back, one goes forward again. Beside it "What is still out?". |
| Scores | 5-look-up | One row for each round with both teams and the calls, then the total and the target. |
| Seat | 5-look-up | A small sheet beside the seat. A tap anywhere closes it. |
| Round result, match result | 6-results | Points, calls, total. No cards. Below a round result: Home, Tricks and Next round. Below a match result: Bot report, Home and Play again. |
| Bot report | 6-results | A sheet over the match result. |
| Menu | none | A sheet with Continue and Leave the match. |

## Moments

- **A Tichu call:** the word crosses the table in large letters, with the name of the caller below. It stays 1.5 s, then the word stands at the seat. Several calls come one after the other. While the player still answers the question about Grand Tichu, the call of another seat waits.
- **A bomb:** the word "Bomb" appears in large letters **close to the player who plays it**: beside the name of Left or Right (above it on a small phone), under the name of the partner, and for the own bomb just above the hand. It covers no card of the bomb, and it takes the place of a call that shows at the same time. It stays 1.5 s.
- A moment never waits for a tap and never blocks one.

## Motion

| What | Time |
|---|---|
| a play goes from its seat, or from the hand, to the middle | 250 ms |
| the beaten play slides back to its player | the same 250 ms |
| a finished trick lies still | 1 s |
| the trick goes to the seat that takes it | 300 ms |

The next play ends the wait at once: the screen never lags behind the match. When the phone asks for less motion, the cards change place with no movement.

The phone vibrates briefly when the turn comes to the player. It does not vibrate for anything else. There is no sound.

## Words

| English | German |
|---|---|
| Tricks, Scores, Menu | Stiche, Punkte, Menü |
| Pass, Play | Passen, Spielen |
| passes | passt |
| 30 points | 30 Punkte |
| Bomb | Bombe |
| Call Tichu? 100 points if you go out first, minus 100 if not. | Tichu ansagen? 100 Punkte, wenn du zuerst fertig bist, sonst 100 Minuspunkte. |
| Your first 8 cards. Call Grand Tichu? | Deine ersten 8 Karten. Grosses Tichu ansagen? |
| One card for each player | Für jeden eine Karte |
| Who gets the Dragon trick? | Wer bekommt den Drachenstich? |
| Which card do you wish for? | Welche Karte wünschst du dir? |
| What is still out? | Was ist noch draussen? |
| Who sits where? | Wer sitzt wo? |
| Play again | Nochmals spielen |
