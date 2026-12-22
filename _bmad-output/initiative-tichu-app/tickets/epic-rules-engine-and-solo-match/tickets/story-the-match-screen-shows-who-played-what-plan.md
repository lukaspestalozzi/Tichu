---
title: 'The match screen shows who played what'
type: feature
ticket: '5'
created: '2026-12-22'
status: built
baseline_revision: '01bc82c95782267d94b04c128d47c530bc970249'
route: full
route_source: auto
risk: medium
review: quick
review_source: pinned
lenses_ran: [quick]
review_loop_iteration: 0
context:
  - _bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md
  - _bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-the-match-screen-shows-who-played-what.md
  - _bmad-output/initiative-tichu-app/deferred-work.md
---

<frozen-after-approval reason="human-owned intent — do not modify unless human renegotiates">

## Intent

**Traces:** E01-REQ-41 to E01-REQ-46, INV-1, INV-2, INV-7, AD-5, AD-8

**Problem:** Q played a match on a phone and found the table hard to read. The plays of a trick stand in one row in the middle, so it is not clear at a glance who played what. A finished trick is gone from the screen. Every hand card looks playable. The cards from the exchange stay marked until the player's own first play.

**Approach:** The engine keeps the finished tricks of the current round in the game state and in every seat view. The match screen draws the last play of each seat in front of that seat, opens the finished tricks as a "memory helper", dims the hand cards that fit no legal play with the selected cards, and marks the cards from the exchange only until any seat plays the first card. The finished tricks replace the "last move" of the table snapshot.

## Boundaries & Constraints

**Always:**
- INV-1: the screen shows what the engine says. The legal moves of the session decide which cards are dim; the screen holds no rule of its own. "Play" still sends any selection, so the reason of the engine reaches the player.
- INV-2: the finished tricks are in the seat view of every seat, also of a bot. They are public: every player at a real table saw them. The declared information access "sees what a player in this seat sees" stays true.
- INV-7: every new text is in `app_en.arb` and `app_de.arb`. German uses Swiss spelling (ss, never ß).
- AD-8: the JSON form stays the only encoding of game data. A changed form gets a new schema version; a decoder reads only its own version and throws `FormatException` for every other input. No migration code.
- Spine conventions: controllers are `ChangeNotifier` or `ValueNotifier`; `package:material_ui/material_ui.dart`; the packages stay pure Dart and return codes, never text. The match screen is landscape only with all 14 cards of the player in one row.
- The simulation prints the same lines as before for the same seed.

**Never:**
- No change to which moves are legal or to the score of a round.
- No trick history of earlier rounds, no settings screen, no switch for the memory helper (Q, 2026-12-22: the switch comes with the settings screen of E04; until then the helper is always on), no new dependency.
- No hand card of another seat in a seat view, apart from what was played.
- Do not skip, weaken or delete an existing test. Tests of the "last move" and of the row of plays in the middle of the table change with the things they test (see Design Notes).

## I/O & Edge-Case Matrix

| ID | Scenario | Input / State | Expected Output / Behavior | Error Handling |
|----|----------|--------------|---------------------------|----------------|
| E01-REQ-41 | Finished tricks in the state | 1,000 random rounds | After each trick the state has one more finished trick with the plays in order and the seat that took it. The cards of the tricks that a seat took equal the won cards of that seat. Every seat view holds the same list | A new round starts with no finished trick |
| E01-REQ-41 | Special tricks | A led Dog; a Dragon trick given away | The Dog is a finished trick of one play. The Dragon trick names the seat that won it and the seat that got it | No error expected |
| AD-8 | JSON round trip | Game states and table snapshots with finished tricks | Decoding gives an equal object | A saved match of the schema version before is unreadable: `FormatException` |
| E01-REQ-42 | Plays at the seats | An open trick with plays of 3 seats, one seat played twice, one seat passed | The last play of each seat lies in front of that seat; the highest play is marked; "passed" shows at the seat that passed | A straight of 14 cards fits at each seat on a phone of 568 x 320 |
| E01-REQ-42 | After a trick | The trick is empty and the round has a finished trick | One line says what happened: the seat that took the trick, or the led Dog, or the Dragon trick with giver and receiver | The line also shows after a resume of a saved match |
| E01-REQ-43 | Memory helper, tricks | 2 finished tricks, tap on the memory helper button | Both tricks in order, each play with its seat and cards, and the seat that took the trick | With no finished trick the helper says so |
| E01-REQ-43 | Memory helper, cards | The same state, with an open trick of one play | All 56 cards in a fixed order; a card is marked as played when it is in a finished trick or in the open trick; the cards of the player's own hand have their own mark | A card that nobody has shown is plain |
| E01-REQ-44 | Playable cards | A pair is led; the hand has one pair that beats it and single cards; it is the turn of the player | The single cards are dim. After a tap on one card of the pair only its partner stays bright | When the legal moves hold no play of cards, no card is dim. A dim card can still be selected |
| E01-REQ-45 | Exchange mark | After the exchange; then another seat plays the first card | The 3 received cards are marked before the play and not after it | No mark after a resume in the middle of a round |
| E01-REQ-34 | Round result | A round ends | The result view still shows the last play of the round, now from the finished tricks | Also after a resume in the phase `roundEnd` |

</frozen-after-approval>

## Code Map

- `packages/tichu_engine/lib/src/engine.dart` -- `_collectTrick(state, toSeat)` is the one place that moves the open trick to the won cards (normal trick, led Dog, Dragon gift); the deal of a new round resets the round fields
- `packages/tichu_engine/lib/src/game_state.dart` -- `GameState` (with `trick`, `won`, `copyWith`, `toJson`, `fromJson`), `TrickPlay`
- `packages/tichu_engine/lib/src/seat_view.dart` -- `SeatView`, `viewFor`
- `packages/tichu_engine/lib/src/json.dart` -- `engineSchemaVersion` and the JSON readers
- `packages/tichu_table/lib/src/table.dart` -- `TableSnapshot.lastMove`, `SeatMove`, `tableSchemaVersion`, `Table._advance`
- `packages/tichu_table/lib/src/game_session.dart` -- `SessionView.lastMove`, `SessionView.of` (hides the exchange cards of another seat)
- `app/lib/match/match_controller.dart` -- `receivedCards` (mark until the player holds fewer than 14 cards), `lastTableMove` and `_noteLastMove`, the selection, `playChoice`
- `app/lib/match/match_screen.dart` -- `_TableArea`, `_MessageLine` (prompt, rejection, last move), `_ScoreLine`
- `app/lib/match/seat_panel.dart` -- `SeatPanel`, `CardFan`, `TrickView` (the row of plays in the middle)
- `app/lib/match/hand_row.dart`, `card_face.dart`, `result_view.dart`, `texts.dart` (`lastMoveText`)
- `app/test/support.dart` -- `seatView(...)`, `sessionView(view, by:, move:)`, `trickPlay`, `pumpMatch`, `loadPhoneFont`; `app/test/layout_test.dart` -- layout checks at 800x360, 640x360, 568x320
- `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md` -- AD-5 names the content of a table snapshot

## Tasks & Acceptance

**Execution:**
- [x] `packages/tichu_engine/lib/src/` -- a `FinishedTrick` (plays in order, the seat that took it; the seat that won it is the seat of the last play); `GameState.tricks` for the current round, filled in `_collectTrick`, empty at each deal; `SeatView.tricks`; JSON with a new `engineSchemaVersion` -- E01-REQ-41, AD-8
- [x] `packages/tichu_engine/test/` -- property test over 1,000 random rounds (tricks against `won`, order, reset at a new round); a led Dog and a Dragon gift; JSON round trip with tricks; the schema version before is a `FormatException` -- E01-REQ-41, AD-8
- [x] `packages/tichu_table/lib/src/` -- remove `SeatMove`, `TableSnapshot.lastMove` and `SessionView.lastMove` with their JSON and tests; new `tableSchemaVersion` -- AD-5, AD-8
- [x] `app/lib/match/` -- plays at the seats in place of the row in the middle; "passed" at the seat; the highest play marked; the line after a trick from the last finished trick; the result view reads the last play of the round from the finished tricks; remove `lastTableMove`, `_noteLastMove` and `lastMoveText` -- E01-REQ-42, E01-REQ-34
- [x] `app/lib/match/` -- memory helper: a button on the match screen that opens the finished tricks of the round and the overview of all 56 cards -- E01-REQ-43
- [x] `app/lib/match/` -- dim hand cards from the legal moves and the selection -- E01-REQ-44
- [x] `app/lib/match/match_controller.dart` -- `receivedCards`: marked while the round has no finished trick, the open trick is empty and the phase is `playing` -- E01-REQ-45
- [x] `app/lib/l10n/app_en.arb`, `app_de.arb` -- new texts; remove the texts that are no longer used -- INV-7
- [x] `app/test/` -- widget tests for each row of the matrix; layout tests at 800x360, 640x360 and 568x320 with a play at each seat (a straight of 14 cards at one seat, the hand of the player with 14 cards) -- all rows
- [x] `_bmad-output/initiative-tichu-app/arch-spine-tichu-app/arch-spine-tichu-app.md` -- AD-5: a table snapshot holds the state version, the game state and the holders; the game state keeps the finished tricks of the round. `deferred-work.md`: a `resolved` line on the entry about the lost "last play" after a resume -- spine

**Acceptance Criteria:**
- E01-REQ-41: WHEN the property test plays 1,000 random rounds, the cards of the finished tricks that each seat took shall equal the won cards of that seat at every state.
- E01-REQ-42: WHEN the layout tests run at 568 x 320 with a play at every seat, no widget shall overflow and each play shall lie nearer to its own seat panel than to any other.
- E01-REQ-44: WHEN the legal moves hold neither a play of cards nor a pass, no hand card shall be dim. (Changed on 2026-12-22, see the Plan Change Log.)
- E01-REQ-46: WHEN the legal moves hold a pass and no play of cards, every hand card that is not selected shall be dim and "Pass" shall be the filled button.
- The simulation output for `--matches 300 --seed 1` is the same text as at the baseline revision.
- The existing gate stays green: `dart analyze --fatal-infos` and `dart test` in each package, `flutter analyze` and `flutter test` in `app/`, and 1,000 simulated matches with `finished 1000, failed 0`.

## Implementation Notes

- Engine: `FinishedTrick(plays, takenBy)` in `packages/tichu_engine/lib/src/game_state.dart`, with `wonBy` (the seat of the last play) and `cards`. `_collectTrick` appends one for a normal trick, a led Dog and a Dragon gift. The deal of a round starts with an empty list. `won` is unchanged; the score still reads it. `SeatView.tricks` is the same list for every seat.
- Schema versions: `engineSchemaVersion` and `tableSchemaVersion` are 2. The JSON form of a game state has the field `tricks` (always written). A text of version 1 is a `FormatException`; the app deletes such a saved match and says so (E01-REQ-39, existing behaviour).
- Table: `SeatMove`, `TableSnapshot.lastMove` and `SessionView.lastMove` are gone. `Table._advance` takes the next state only.
- Plays at the seats: `app/lib/match/table_plays.dart` (`seatActionOf`, `SeatPlay`, `TablePlays`). The plays of the 3 other seats lie in the box between the seat panels: left seat at the left panel, partner under the top panel, right seat at the right panel. They share the width by what they need. The play of the player lies in the action bar, between the panel of the player and the buttons, above the hand. This place is the one that is nearest to the panel of the player at every size.
- A seat shows its last play of the open trick for as long as the trick is open, as cards lie on a real table. A seat in `view.passes` (a pass since the top play) shows "passed" on its cards, or the word alone when it has no play in the trick. The next play takes the word away. (Changed in review pass 1; before, "passed" stood in the place of the cards and the cards came back at the next play.) The top play has a border in the primary colour (key `top-play`); an earlier play has the opacity 0.55. The old line of the last action inside a seat panel and `TrickView` are removed.
- A play shrinks in 2 steps: the cards overlap up to a step of 0.4 card widths, then the cards get narrower down to 20 px. 4 plays of 14 cards fit 568 x 320 that way.
- Added beyond the plan, for reading a play: `cardsInPlayOrder` puts the Mah Jong first and the Phoenix at the rank that it stands for (the engine holds the cards by id, with the special cards at the end). `CardFace.inView` shrinks the rank of a card under the next card of a tight fan, so a 10 does not read as a 1. Both hold for the plays at the seats, the memory helper and the last play of the result view. The hand row is unchanged.
- Line after a trick (`afterTrickText`, key `after-trick`): the texts are "{seat}: took the trick" / "{seat}: Stich gewonnen", not "{seat} takes the trick" as in the Design Notes. The seat can be "You" / "Du", and "You takes" / "Du nimmt" is wrong grammar. A rejection, a failure and a prompt show in its place.
- Memory helper: `app/lib/match/memory_helper.dart`, a dialog (key `tricks-panel`) with the card overview on the left and the list of tricks on the right. The overview shows all 56 cards with no scrolling at 568 x 320. A played card is grey and struck through, a card of the own hand has a green frame, and a legend says so. The list jumps to its end when the helper opens and when a trick ends while it is open, so the newest trick is in sight. The helper follows the match while it is open. The button `tricks-button` in the score line reads "Tricks: N" / "Stiche: N".
- Further keys for tests: `trick-row-N-taken`, `trick-row-N-play-M`, `tricks-list`, `overview`.
- Dim cards: `MatchController.dimmedCards` computes the set once for each view and each selection. `CardFace.dimmed` draws a grey layer over the card; the card stays opaque. Measured in `who_played_what_test.dart` on the development machine: a lead with 14 cards (Mah Jong, 2 cards of each rank from 2 to 7, Phoenix) has 7,508 legal plays, the wishes counted, and one computation takes about 35 µs (30 to 41 µs in 3 runs). The test demands less than 4 ms.
- Exchange mark: `receivedCards` is empty unless the phase is `playing`, the open trick is empty and the round has no finished trick.
- Texts: removed `lastMoveDog`, `lastMovePass`, `lastMoveDragonTrick`. New: `afterTrickTaken`, `afterTrickDog`, `afterTrickDragon`, `tricksButton`, `tricksTitle`, `tricksClose`, `tricksEmpty`, `trickNumber`, `trickTakenBy`, `overviewPlayed`, `overviewOwn`, `overviewPlayedCard`, `overviewOwnCard`. `l10n_untranslated.json` is empty.
- Changed existing tests: the tests of the last move in `match_screen_test.dart`, `saved_match_test.dart`, `solo_match_test.dart`, `local_game_session_test.dart`, `snapshot_test.dart` and `table_test.dart` now check the finished tricks, the plays at the seats and the line after a trick. The test of a pass that ends a trick expects the seat that took the trick, since the old text "passed, the trick is over" is gone. The test of an unknown schema version of the table form uses version 3, and 2 new cases check that version 1 is unreadable. `support.dart` builds a view with `tricks`, and `won` follows from them.
- Measured: the longest snapshot of the test matches has 3,779 characters of JSON (1,457 before this ticket). The test bound of 4,096 characters holds. The spine assumption "at most 2 kB" was wrong after this change; it now names the measured number, and `deferred-work.md` has an entry for E03.
- Not checked here: an APK and a phone. The container has no Android SDK. The arrow in "Dragon trick: {winner} → {receiver}" is not in the Roboto files of the Flutter SDK; a phone draws it from a fallback font, as it did for the old text with the same arrow.

## Plan Change Log

- 2026-12-22, before the build: Q answered the 3 open questions. The memory helper has no switch until the settings screen of E04 exists; it shows the finished tricks and all 56 cards with the played ones marked; the dimming follows the selection. The frozen block was written with these answers.
- 2026-12-22, review pass 1: the Design Notes said that a seat that passed shows "passed" in the place of its play. That made the cards of a seat vanish and come back within one trick. The seat now keeps its cards and shows "passed" on them. KEEP: everything else of the build.
- 2026-12-22, after Q's test of the APK: Q wrote that all cards should be grey and "Pass" highlighted when no card can be played. The frozen matrix row of E01-REQ-44 said "When the legal moves hold no play of cards, no card is dim"; that stays true only when the player cannot pass either. New E01-REQ-46 for the button. Test first: "when the player can only pass, every hand card is dim and "Pass" is the marked button" failed with no dim card, then passed. One older expectation (no dim card when the player can only pass) moved into that test with the new result.

## Review Triage Log

Pass 1 (quick lens, 2026-12-22, diff from the baseline to the working tree after the build): 0 high, 1 medium, 3 low, 0 false, 0 maybe-false. The reviewer found no unmet matrix row and no broken invariant.

| Finding | Verdict | Route | Evidence and action |
|---------|---------|-------|---------------------|
| A seat that passed earlier in the trick shows its old play again after the next play: its place goes 5, "passed", 5 (E01-REQ-42) | medium | patch | True: `view.passes` holds only the passes since the top play. The seat view has no older pass, and the screen must not guess one (INV-1). Fix on the screen side: the cards of a seat stay in front of it for the whole trick, and "passed" lies on them while the seat is in `view.passes`. New test "the cards of a seat stay in front of it for the whole trick"; 4 expectations of older tests follow the new look. I looked at the result at 568 x 320. |
| The acceptance criterion "simulation output for 300 matches equals the baseline" has no evidence in the plan | low | patch | True for the plan text; the implementer had run it. I ran it again: `simulate --matches 300 --seed 1` in a worktree of the baseline revision and in the working tree give the same 301 lines (`cmp`). |
| The trick list of the memory helper does not bring a new trick into sight while the helper is open | low | patch | True: the jump to the end ran once. The list now jumps whenever the number of tricks changes. New tests with 9 tricks at 568 x 320, and for the first trick of a round that ends while the helper is open. |
| The spine says "about 4 kB at most" and "can reach about 5 kB" in one bullet | low | patch | True. The bullet now says that no upper bound is proven, gives the measured 3,779 characters and marks the 5 kB as an estimate. The measurement over BLE stays with E03 (`deferred-work.md`). |

## Design Notes

- Finished trick: when the engine collects a trick it appends `FinishedTrick(plays: the open trick, takenBy: toSeat)`. The winner is the seat of the last play. For a Dragon trick `takenBy` differs from the winner. A led Dog is a trick of one play; the engine already collects it with `_collectTrick`. `won` stays as it is, because the score reads it; the property test ties the two together.
- Why the "last move" goes: ticket 1.3 added the last accepted move to the table snapshot so the screen could show a led Dog, the pass that ended a trick and the last play of a round. The finished tricks carry the same facts, they are part of the game state, and they survive a resume (open point from the review of ticket 1.4). Two sources for one fact would drift, so the last move is removed and not kept beside the tricks.
- Schema versions: both forms change (`GameState` gains `tricks`, `TableSnapshot` loses `lastMove`), so both versions go to 2. A match that the app saved before is unreadable after the update; the app already deletes it and says so (E01-REQ-39).
- Table layout, landscape: the play of seat 3 lies right of the left seat panel, the play of seat 2 under the top panel, the play of seat 1 left of the right panel, the play of the player above the hand. Each play is a `CardFan` that shrinks or overlaps to fit its place. The highest play (the last one in the open trick) has a clear mark, for example a coloured border, and the earlier plays are a little faded as today. A seat that played more than once in the trick shows its last play only. A seat that passed since its last play shows "passed" in that place.
- Line after a trick (in the place of the old last-move line, keys below): while the open trick is empty in the phase `playing` and the round has a finished trick, show one of: "{seat}: played the Dog" for a trick that is one Dog; "Dragon trick: {winner} → {receiver}" when `takenBy` differs from the winner; else "{seat} takes the trick". A prompt or a rejection has priority, as today.
- Memory helper: a button with a text label ("Tricks" / "Stiche") and the number of finished tricks, in the score line. It opens a dialog or a panel with 2 parts. Part 1 is the card overview: all 56 cards in a fixed grid (one row for each suit from 2 to Ace, and the 4 special cards), small. A played card (in a finished trick or in the open trick) is clearly marked, for example faded with a line through it; a card in the player's own hand has another mark; every other card is plain. Part 2 is a scrollable list: one row for each finished trick, oldest first, with its number, each play as seat name and small cards, and "taken by {seat}". The player closes the helper and is back at the table. Both parts must be usable on 568 x 320: side by side, or one scroll view, whichever fits.
- Dim cards: a hand card is bright when some `PlayCards` in the legal moves of the session contains all selected cards and this card. Selected cards keep their raised look. When the legal moves hold no `PlayCards` and no `Pass` (not the player's turn and no bomb, or another phase), no card is dim. When they hold `Pass` and no `PlayCards` (the player can only pass), every unselected card is dim, and "Pass" is the filled button with "Play" as the outlined one (`MatchController.canOnlyPass`). When the selection fits no legal play, every unselected card is dim. Compute the set once for each change of view or selection, not in each card widget. A lead with 14 cards can have a few thousand legal plays: measure that the computation stays well under one frame (about 16 ms) on that case and say the number in the Implementation Notes.
- Exchange mark: the first card of the round is played when the open trick is not empty or a finished trick exists (a led Dog is a finished trick at once).
- Bots: the random bot ignores the tricks. E02 may use them.
- Keys for tests: `play-seat-N` for the play in front of seat N, `passed-seat-N`, `top-play` on the marked play, `after-trick` for the line after a trick, `tricks-button`, `tricks-panel`, `trick-row-N` (N from 1), `tricks-empty`, `tricks-close`, `overview-<card>` for a card of the overview with the card in the text form of the engine (for example `overview-Kj`), with a test helper that tells played, own and plain apart; a dim hand card is found by a test helper that reads its opacity or a flag, as `isRaised` does for the selection.

## Verification

Environment: run `export PATH=/opt/flutter-sdk/flutter/bin:$PATH` in every shell call (Flutter 3.50.3; CI uses 3.50.4). pub.dev is reachable. Resolve dependencies with `flutter pub get` at the repository root (plain `dart pub get` fails in this workspace). The container has no Android SDK: do not try to build an APK or run on a device; CI does that after the push. Do not commit and do not push. Layout tests that measure text must load the phone font with `loadPhoneFont` through `tester.runAsync`.

**Commands:**
- `for d in packages/*/; do (cd $d && dart analyze --fatal-infos && dart test); done` -- expected: no issues, all tests pass (the engine suite takes 1 to 3 minutes; run it once at the end)
- `cd app && flutter gen-l10n && flutter analyze && flutter test` -- expected: no issues, all tests pass
- `cd packages/tichu_table && dart run tichu_table:simulate --matches 1000 --seed 1` -- expected: last line `finished 1000, failed 0`
- `dart format --output=none --set-exit-if-changed packages app/lib app/test` -- expected: 0 changed
