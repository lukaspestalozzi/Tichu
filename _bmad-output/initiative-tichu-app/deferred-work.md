# Deferred work

- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-four-random-bots-finish-1000-matches-with-no-crash-plan.md`
  summary: `MatchSetup` holds no bot specification, against the spine convention; the specifications travel as seat holders in the table snapshot.
  evidence: `packages/tichu_engine/lib/src/game_state.dart` (`MatchSetup` has seed and target points only). Ticket 1.4 (save and resume) must store the holders; decide there.
  resolved: 2026-12-22 in ticket 1.4. The bot specifications stay in the holders of the table snapshot, and the spine convention "Match setup" says so.
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-four-random-bots-finish-1000-matches-with-no-crash-plan.md`
  summary: After `_nextEvent` returns, `Table._step` does not read `_interrupted` again, so a move can be applied one microtask after `replaceDriver` or `stop`.
  evidence: `packages/tichu_table/lib/src/table.dart`, `_step` and `_nextEvent`. No test shows the window. Check it in E03, where a bot takes over the seat of a dropped player during play.
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-four-random-bots-finish-1000-matches-with-no-crash-plan.md`
  summary: At a table with a human, a bot cannot call Tichu before the exchange, because the table asks the bots only when every human seat has given its cards.
  evidence: `packages/tichu_table/lib/src/table.dart`, step 2 (`holdBots`). The random bot does not care. E02 decides how a bot with a plan calls before the exchange.
  resolved: 2026-12-22 in story 1 of E02 (the heuristic bot beats the random bot in simulation). At the start of the exchange the table asks each bot seat one time for a Tichu call, before it asks any seat for exchange cards, also at a table with a human (E02-REQ-05).
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-player-plays-a-solo-match-on-a-phone-plan.md`
  summary: The app cannot show the bot faults and the table log of a solo match, and the longest bot move of a solo table includes the bot pace, so it is no measure for OKR-4.
  evidence: `app/lib/app_log.dart` keeps the log lines in memory with no screen for them; `packages/tichu_table/lib/src/local_game_session.dart` waits inside the bot driver. E04 adds the screen for the log ("copy log"). E02 measures the thinking time of a bot without the pace, when the first bot that thinks exists.
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-solo-match-resumes-after-the-app-closes-plan.md`
  summary: A table snapshot holds only the last accepted move, so a resumed match screen loses the "last play" row of the round result and the line for a led Dog, a trick-ending pass or a Dragon gift when a call or "Next round" came after that move.
  evidence: `app/lib/match/match_controller.dart` (`_noteLastMove` keeps the last table move in memory only); in `roundEnd` the bots answer `StartNextRound` at once, so every saved `roundEnd` snapshot has that as its last move. The story for Q's UI feedback of 2026-12-22 (played cards in front of each seat, finished tricks in a "memory helper") changes what the state keeps about played cards; settle it there.
  resolved: 2026-12-22 in ticket 5. The game state keeps the finished tricks of the round, and the table snapshot holds no last move. The match screen reads the "last play" row and the line after a trick from the finished tricks, also after a resume.
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-a-solo-match-resumes-after-the-app-closes-plan.md`
  summary: A saved match that decodes but names a bot id that `createBot` does not know makes "Continue" throw on every tap; the save is not deleted and the player gets no message.
  evidence: `app/lib/saved_match.dart` (`_decode` checks the phase and the number of human seats only), `packages/tichu_bots/lib/src/create_bot.dart`. Not reachable today: only the bot id `random` exists, and an APK update needs an uninstall. E02 decides when it changes the bot ids: a new schema version, or a check of the bot ids in the decoder.
- source_plan: `_bmad-output/initiative-tichu-app/tickets/epic-rules-engine-and-solo-match/tickets/story-the-match-screen-shows-who-played-what-plan.md`
  summary: With the finished tricks of the round a table snapshot is up to 3,779 characters of JSON in the tests, against 1,457 before this ticket, and a round of single-card plays can reach about 5 kB. The spine assumed 2 kB for the BLE link.
  evidence: `packages/tichu_table/test/snapshot_test.dart` (the longest snapshot of 11 simulated matches; the test demands less than 4,096 characters). Each card of a finished trick is in `tricks` and in `won`, and each play writes `"phoenixRank":null`. E03 measures the size and the delay over BLE and decides whether to pack the form (AD-8) or to send the finished tricks apart from the snapshot.
