import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'bot_report.dart';
import 'match_controller.dart';
import 'match_table.dart';
import 'memory_helper.dart';
import 'points_table.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'table_notices.dart';
import 'texts.dart';

/// The result of a round on a paper sheet: the points of both teams, a
/// double victory, the calls that were made and failed, and under it
/// "Next round", the way home and the tricks of the round. At the end of the
/// match the same view names the winning team (E01-REQ-34) and offers "Play
/// again" (E05-REQ-43). It shows no played card (E05-REQ-42).
///
/// A match with no [onPlayAgain], the match of a Bluetooth table, shows
/// no "Play again": its players go home after the result.
///
/// At the end of the match the view also names the bot level of each bot
/// seat (E02-REQ-19) with the limits of a search bot (E04-REQ-27), and the
/// button "Bot report" opens the bot report of the game session
/// (E02-REQ-11). A session with no bot report gets no button.
///
/// At a Bluetooth [table] the round result has the lines of
/// [RoundResultNotices], and the match result of the host the counts of
/// [MatchCounts].
class ResultView extends StatelessWidget {
  const ResultView({
    super.key,
    required this.controller,
    required this.onHome,
    required this.onPlayAgain,
    required this.memoryHelper,
    this.table,
  });

  /// The switch of the memory helper, for "Tricks" (E04-REQ-15).
  final bool memoryHelper;

  /// The Bluetooth table, or null for a solo match.
  final MatchTable? table;

  final MatchController controller;
  final VoidCallback onHome;

  /// "Play again", or null for a match that offers none.
  final VoidCallback? onPlayAgain;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final own = controller.ownTeam;
    final other = 1 - own;
    final result = view.result!;
    final winner = view.winningTeam;
    final first = view.finishOrder.isEmpty ? null : view.finishOrder.first;
    // Only at the end of the match.
    final botLevels = winner == null ? null : botLevelsText(l10n, controller);

    PointsRow row(String id, String label, List<int> points) =>
        (id: id, label: label, own: points[own], other: points[other]);

    return Center(
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 480),
        child: Column(
          key: const Key('result'),
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          spacing: 10,
          children: [
            Flexible(
              child: OnPaper(
                child: DecoratedBox(
                  decoration: sheetDecoration,
                  child: SingleChildScrollView(
                    padding: const EdgeInsets.fromLTRB(18, 10, 18, 12),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        if (winner == null)
                          Text(
                            l10n.roundNumber(view.roundIndex + 1),
                            style: paperTheme.textTheme.titleLarge,
                          )
                        else
                          Text(
                            winner == own
                                ? l10n.matchWonOwn
                                : l10n.matchWonOther,
                            key: const Key('winner'),
                            style: paperTheme.textTheme.titleLarge,
                          ),
                        if (botLevels != null)
                          Text(
                            botLevels,
                            key: const Key('bot-levels'),
                            style: sheetText.copyWith(
                              fontSize: smallestText(context),
                            ),
                          ),
                        const SizedBox(height: 2),
                        PointsTable(
                          teams: (l10n.teamOwn, l10n.teamOther),
                          head: true,
                          rows: [
                            row(
                              'card-points',
                              l10n.resultCardPoints,
                              result.cardPoints,
                            ),
                            row(
                              'call-points',
                              l10n.resultCallPoints,
                              result.callPoints,
                            ),
                            row('round', l10n.resultRound, result.score),
                          ],
                          total: row('total', l10n.resultTotal, view.totals),
                        ),
                        const SizedBox(height: 4),
                        Wrap(
                          spacing: 14,
                          children: [
                            if (result.doubleVictory && first != null)
                              Text(
                                teamOf(first) == own
                                    ? l10n.doubleVictoryOwn
                                    : l10n.doubleVictoryOther,
                                key: const Key('double-victory'),
                                style: resultText,
                              ),
                            for (final MapEntry(key: seat, value: text)
                                in callResults(
                                  l10n,
                                  view.calls,
                                  first,
                                  controller.positionOf,
                                ).entries)
                              Text(
                                text,
                                key: Key('call-result-$seat'),
                                style: resultText,
                              ),
                          ],
                        ),
                      ],
                    ),
                  ),
                ),
              ),
            ),
            if (table case final table?
                when winner == null &&
                    (hasTableNotice(controller, table) ||
                        table.waitingPlayers.isNotEmpty))
              RoundResultNotices(controller: controller, table: table),
            Row(
              mainAxisAlignment: MainAxisAlignment.spaceBetween,
              spacing: 12,
              children: [
                Flexible(
                  child: FittedBox(
                    fit: BoxFit.scaleDown,
                    child: Row(
                      spacing: 12,
                      children: [
                        if (winner != null && controller.botReport != null)
                          _button(
                            OutlinedButton(
                              key: const Key('bot-report'),
                              onPressed: () {
                                // The report of now, from the session.
                                final report = controller.botReport;
                                if (report == null) return;
                                showBotReport(context, controller, report);
                              },
                              child: Text(l10n.botReport),
                            ),
                          ),
                        _button(
                          OutlinedButton(
                            key: const Key('back-home'),
                            onPressed: onHome,
                            child: Text(l10n.backToHome),
                          ),
                        ),
                        if (winner == null)
                          _button(
                            OutlinedButton(
                              key: const Key('tricks-button'),
                              onPressed: () => showMemoryHelper(
                                context,
                                controller,
                                on: memoryHelper,
                              ),
                              child: Text(l10n.tricksButton),
                            ),
                          ),
                      ],
                    ),
                  ),
                ),
                if (winner != null) ...[
                  if (onPlayAgain != null)
                    _button(
                      FilledButton(
                        key: const Key('play-again'),
                        onPressed: onPlayAgain,
                        child: Text(l10n.playAgain),
                      ),
                    ),
                  if (table case final table? when table.isHost)
                    MatchCounts(table: table),
                ] else if (controller.canStartNextRound)
                  _button(
                    FilledButton(
                      key: const Key('next-round'),
                      onPressed: controller.sending
                          ? null
                          : controller.startNextRound,
                      child: Text(l10n.nextRound),
                    ),
                  )
                else
                  Text(l10n.waitingForOthers, style: tableText),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _button(Widget button) =>
      SizedBox(height: TableLayout.buttonHeight, child: button);
}
