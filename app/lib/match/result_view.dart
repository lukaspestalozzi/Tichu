import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'bot_report.dart';
import 'match_controller.dart';
import 'seat_panel.dart';
import 'styles.dart';
import 'texts.dart';

/// The result of a round: the points of both teams, the calls that were
/// made and failed, a double victory, and "Next round". At the end of the
/// match the same view names the winning team and leads back to the home
/// screen (E01-REQ-34).
///
/// At the end of the match the view also names the bot level of each bot
/// seat under the winning team (E02-REQ-19), and the button "Bot report"
/// opens the bot report of the game session (E02-REQ-11). A session with
/// no bot report gets no button.
class ResultView extends StatelessWidget {
  const ResultView({super.key, required this.controller, required this.onHome});

  final MatchController controller;
  final VoidCallback onHome;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final own = controller.ownTeam;
    final other = 1 - own;
    final result = view.result!;
    final score = result.score;
    final winner = view.winningTeam;
    final first = view.finishOrder.isEmpty ? null : view.finishOrder.first;
    // The last play of the round is the last play of its last finished
    // trick: the game state keeps it, also after a resume (E01-REQ-34).
    final lastPlay = controller.lastTrick?.plays.last;
    // Only at the end of the match.
    final botLevels = winner == null ? null : botLevelsText(l10n, controller);
    final hasBotReport = winner != null && controller.botReport != null;

    // [id] names the row in the keys of its 2 numbers.
    TableRow row(String id, String label, int ownValue, int otherValue) =>
        TableRow(
          children: [
            Text(label, style: smallText),
            Text(
              '$ownValue',
              key: Key('$id-own'),
              style: strongText,
              textAlign: TextAlign.end,
            ),
            Text(
              '$otherValue',
              key: Key('$id-other'),
              style: strongText,
              textAlign: TextAlign.end,
            ),
          ],
        );

    return SingleChildScrollView(
      key: const Key('result'),
      padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 4),
      child: Center(
        child: OnPaper(
          child: Container(
            constraints: const BoxConstraints(maxWidth: 520),
            padding: const EdgeInsets.symmetric(horizontal: 18, vertical: 8),
            decoration: const BoxDecoration(
              color: Look.paper,
              borderRadius: BorderRadius.all(Radius.circular(4)),
            ),
            child: Builder(
              builder: (context) {
                final theme = Theme.of(context);
                return Column(
                  crossAxisAlignment: CrossAxisAlignment.stretch,
                  children: [
                    if (winner != null) ...[
                      Text(
                        l10n.matchResultTitle,
                        style: smallText,
                        textAlign: TextAlign.center,
                      ),
                      Text(
                        winner == own ? l10n.matchWonOwn : l10n.matchWonOther,
                        key: const Key('winner'),
                        style: theme.textTheme.titleLarge,
                        textAlign: TextAlign.center,
                      ),
                      if (botLevels != null)
                        Text(
                          botLevels,
                          key: const Key('bot-levels'),
                          style: smallText,
                          textAlign: TextAlign.center,
                        ),
                    ] else
                      Text(
                        l10n.roundResultTitle(view.roundIndex + 1),
                        style: theme.textTheme.titleMedium,
                        textAlign: TextAlign.center,
                      ),
                    const SizedBox(height: 6),
                    Table(
                      columnWidths: const {
                        0: FlexColumnWidth(2),
                        1: FlexColumnWidth(1.4),
                        2: FlexColumnWidth(1.4),
                      },
                      children: [
                        TableRow(
                          children: [
                            const SizedBox.shrink(),
                            Text(
                              l10n.teamOwn,
                              style: smallText,
                              textAlign: TextAlign.end,
                            ),
                            Text(
                              l10n.teamOther,
                              style: smallText,
                              textAlign: TextAlign.end,
                            ),
                          ],
                        ),
                        row(
                          'card-points',
                          l10n.resultCardPoints,
                          result.cardPoints[own],
                          result.cardPoints[other],
                        ),
                        row(
                          'call-points',
                          l10n.resultCallPoints,
                          result.callPoints[own],
                          result.callPoints[other],
                        ),
                        row(
                          'round',
                          l10n.resultRound,
                          score[own],
                          score[other],
                        ),
                        row(
                          'total',
                          l10n.resultTotal,
                          view.totals[own],
                          view.totals[other],
                        ),
                      ],
                    ),
                    const SizedBox(height: 4),
                    if (result.doubleVictory && first != null)
                      Text(
                        teamOf(first) == own
                            ? l10n.doubleVictoryOwn
                            : l10n.doubleVictoryOther,
                        key: const Key('double-victory'),
                        style: strongText,
                        textAlign: TextAlign.center,
                      ),
                    for (var seat = 0; seat < seatCount; seat++)
                      if (view.calls[seat] != TichuCall.none)
                        Text(
                          seat == first
                              ? l10n.callMade(
                                  seatText(l10n, controller.positionOf(seat)),
                                  callText(l10n, view.calls[seat]),
                                )
                              : l10n.callFailed(
                                  seatText(l10n, controller.positionOf(seat)),
                                  callText(l10n, view.calls[seat]),
                                ),
                          key: Key('call-result-$seat'),
                          style: smallText,
                          textAlign: TextAlign.center,
                        ),
                    if (lastPlay != null)
                      // The play that ended the round never lay on the table.
                      Padding(
                        padding: const EdgeInsets.only(top: 4),
                        child: Row(
                          key: const Key('last-play'),
                          mainAxisAlignment: MainAxisAlignment.center,
                          children: [
                            Text(
                              l10n.lastPlay(
                                seatText(
                                  l10n,
                                  controller.positionOf(lastPlay.seat),
                                ),
                              ),
                              key: const Key('last-play-seat'),
                              style: smallText,
                            ),
                            const SizedBox(width: 8),
                            CardFan(
                              cards: cardsInPlayOrder(lastPlay.combination),
                              cardWidth: 26,
                              maxWidth: 300,
                            ),
                          ],
                        ),
                      ),
                    const SizedBox(height: 6),
                    Center(
                      child: winner != null
                          ? Wrap(
                              alignment: WrapAlignment.center,
                              crossAxisAlignment: WrapCrossAlignment.center,
                              spacing: 12,
                              runSpacing: 4,
                              children: [
                                if (hasBotReport)
                                  OutlinedButton(
                                    key: const Key('bot-report'),
                                    onPressed: () {
                                      // The report of now, from the session.
                                      final report = controller.botReport;
                                      if (report == null) return;
                                      showBotReport(
                                        context,
                                        controller,
                                        report,
                                      );
                                    },
                                    child: Text(l10n.botReport),
                                  ),
                                FilledButton(
                                  key: const Key('back-home'),
                                  onPressed: onHome,
                                  child: Text(l10n.backToHome),
                                ),
                              ],
                            )
                          : controller.canStartNextRound
                          ? FilledButton(
                              key: const Key('next-round'),
                              onPressed: controller.sending
                                  ? null
                                  : controller.startNextRound,
                              child: Text(l10n.nextRound),
                            )
                          : Text(l10n.waitingForOthers, style: smallText),
                    ),
                  ],
                );
              },
            ),
          ),
        ),
      ),
    );
  }
}
