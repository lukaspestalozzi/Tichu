import 'package:material_ui/material_ui.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'match_controller.dart';
import 'points_table.dart';
import 'sheet.dart';
import 'styles.dart';
import 'texts.dart';

/// Opens the scores of the match (E05-REQ-40): one row for each finished
/// round with the points of both teams and the calls, then the totals and
/// the target points.
Future<void> showScores(BuildContext context, MatchController controller) =>
    showPaper<void>(context, (context) {
      final l10n = AppLocalizations.of(context);
      return ShowSheet(
        key: const Key('scores-panel'),
        closeKey: const Key('scores-close'),
        maxWidth: 540,
        // The sheet follows the match while it is open.
        child: ListenableBuilder(
          listenable: controller,
          builder: (context, _) {
            final view = controller.view;
            final own = controller.ownTeam;
            final teams = (l10n.teamOwn, l10n.teamOther);
            return Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  l10n.scoresButton,
                  style: Theme.of(context).textTheme.titleLarge,
                ),
                const SizedBox(height: 4),
                PointsTable(teams: teams, head: true, notes: const []),
                Flexible(
                  child: SingleChildScrollView(
                    key: const Key('scores-rounds'),
                    // The newest round is in sight.
                    reverse: true,
                    child: PointsTable(
                      teams: teams,
                      rows: [
                        for (final (index, round) in view.rounds.indexed)
                          (
                            id: 'round-${index + 1}',
                            label: l10n.roundNumber(index + 1),
                            own: round.score[own],
                            other: round.score[1 - own],
                          ),
                      ],
                      notes: [
                        for (final round in view.rounds)
                          callResults(
                            l10n,
                            round.calls,
                            round.first,
                            controller.positionOf,
                          ).values.join('\n'),
                      ],
                    ),
                  ),
                ),
                PointsTable(
                  teams: teams,
                  total: (
                    id: 'total',
                    label: l10n.resultTotal,
                    own: view.totals[own],
                    other: view.totals[1 - own],
                  ),
                  totalNote: Text(
                    l10n.scoreTarget(view.targetPoints),
                    key: const Key('score-target'),
                    style: sheetText,
                  ),
                ),
              ],
            );
          },
        ),
      );
    });
