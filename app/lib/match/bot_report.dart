import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart' show TichuCall;
import 'package:tichu_table/tichu_table.dart' show BotHolder, BotReport;

import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../look.dart';
import 'match_controller.dart';
import 'sheet.dart';
import 'styles.dart';
import 'texts.dart';

/// A bot seat of the match with the name of its place on the screen and of
/// its bot level. A search bot has its 2 limits beside the level.
typedef BotSeat = ({int seat, String place, String level});

/// The bot seats of the match in the order of the screens: left, partner,
/// right. A seat that a human holds is not in the list.
List<BotSeat> botSeatsOf(AppLocalizations l10n, MatchController controller) => [
  for (final place in botSeatPlaces)
    if (controller.holders[controller.seatAt(place)] case BotHolder(
      :final spec,
    ))
      (
        seat: controller.seatAt(place),
        place: seatText(l10n, place),
        level: botLevelWithLimits(l10n, spec),
      ),
];

/// The line of the match result that names the bot level of each bot seat
/// (E02-REQ-19), and the limits of a search bot (E04-REQ-27): "Bots: Left
/// Rules · Partner Rules · Right Search (40 deals, 1 s)". Null for a match
/// with no bot seat.
String? botLevelsText(AppLocalizations l10n, MatchController controller) {
  final seats = botSeatsOf(l10n, controller);
  if (seats.isEmpty) return null;
  return l10n.resultBots(
    [for (final seat in seats) l10n.resultBotSeat(seat.place, seat.level)]
        .join(' · '),
  );
}

/// Opens the bot report (E02-REQ-11, E02-REQ-26): a sheet with one column
/// for each bot seat and these rows.
///
/// - "Level", "Moves", "Average move", "Longest move" and "Faults": the
///   moves of the bot at its turn, their mean thinking time, the longest
///   time of any request and the bot faults.
/// - "Deals per search", "Fewest deals" and "Ended by time", when the
///   report holds the fewest deals of a seat: the mean and the fewest card
///   distributions that the search bot of the seat played out for one move
///   (OKR-4), and how many of its searches the time limit ended before the
///   deal limit. A seat with no search has "–" there.
/// - "Tichu made", "Grand Tichu made" and "Out first": the calls that the
///   seat made of those it called, and the rounds in which it was out
///   first. A seat with no call, and a match with no finished round, has
///   "–".
///
/// [report] comes from the game session (AD-6). After "Continue" the
/// session counts from there, and the sheet says so in one more line. The
/// last 3 rows come from the finished rounds of the match, which a saved
/// match holds: they count the whole match.
Future<void> showBotReport(
  BuildContext context,
  MatchController controller,
  BotReport report,
) => showPaper<void>(context, (context) {
  final l10n = AppLocalizations.of(context);
  final seats = [
    for (final seat in botSeatsOf(l10n, controller))
      if (report.seats.containsKey(seat.seat)) seat,
  ];
  final withDeals = seats.any(
    (seat) => report.seats[seat.seat]!.fewestDeals != null,
  );
  final rounds = controller.view.rounds;

  // "2 of 3", or "–" when there is nothing to count.
  String ofText(int count, int total) =>
      total == 0 ? '–' : l10n.botReportOf(count, total);

  // The calls [call] that the seat made, of those that it called.
  String callsText(BotSeat seat, TichuCall call) {
    final called = rounds.where((round) => round.calls[seat.seat] == call);
    return ofText(
      called.where((round) => round.first == seat.seat).length,
      called.length,
    );
  }

  // Room between 2 columns: 2 long level names do not run together.
  TableRow line(Widget label, Widget Function(BotSeat seat) value) => TableRow(
    children: [
      Padding(padding: const EdgeInsets.symmetric(vertical: 5), child: label),
      for (final seat in seats)
        Padding(padding: const EdgeInsets.only(left: 8), child: value(seat)),
    ],
  );

  // [id] names the row in the keys of its values.
  TableRow row(String id, String label, String Function(BotSeat seat) value) =>
      line(
        Text(label, style: sheetText),
        (seat) => Text(
          value(seat),
          key: Key('report-$id-${seat.seat}'),
          style: sheetText,
          textAlign: TextAlign.end,
        ),
      );

  return ShowSheet(
    key: const Key('bot-report-dialog'),
    closeKey: const Key('bot-report-close'),
    maxWidth: 540,
    child: Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.stretch,
      children: [
        Padding(
          padding: const EdgeInsets.only(right: ShowSheet.cross),
          child: Text(
            l10n.botReport,
            style: Theme.of(context).textTheme.titleLarge,
          ),
        ),
        const SizedBox(height: 4),
        // The names of the seats stay in sight over the rows, which scroll:
        // a table of its own with the columns of the rows.
        Table(
          columnWidths: const {0: FlexColumnWidth(1.5)},
          defaultColumnWidth: const FlexColumnWidth(),
          border: const TableBorder(bottom: BorderSide(color: Look.line)),
          children: [
            line(
              const SizedBox.shrink(),
              (seat) => Text(
                seat.place,
                style: sheetText.copyWith(fontWeight: FontWeight.w700),
                textAlign: TextAlign.end,
              ),
            ),
          ],
        ),
        Flexible(
          child: SingleChildScrollView(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Table(
                  columnWidths: const {0: FlexColumnWidth(1.5)},
                  defaultColumnWidth: const FlexColumnWidth(),
                  defaultVerticalAlignment: TableCellVerticalAlignment.middle,
                  border: const TableBorder(
                    horizontalInside: BorderSide(color: Look.line),
                  ),
                  children: [
                    row('level', l10n.botReportLevel, (seat) => seat.level),
                    row(
                      'moves',
                      l10n.botReportMoves,
                      (seat) => '${report.seats[seat.seat]!.moves}',
                    ),
                    row(
                      'mean',
                      l10n.botReportMean,
                      (seat) => thinkingTimeText(
                        l10n,
                        report.seats[seat.seat]!.meanThinkingTime ??
                            Duration.zero,
                      ),
                    ),
                    row(
                      'longest',
                      l10n.botReportLongest,
                      (seat) => thinkingTimeText(
                        l10n,
                        report.seats[seat.seat]!.longestThinkingTime,
                      ),
                    ),
                    row(
                      'faults',
                      l10n.botReportFaults,
                      (seat) => '${report.seats[seat.seat]!.faults}',
                    ),
                    if (withDeals) ...[
                      row(
                        'deals-mean',
                        l10n.botReportDealsMean,
                        (seat) =>
                            report.seats[seat.seat]!.meanDeals
                                ?.round()
                                .toString() ??
                            '–',
                      ),
                      row(
                        'deals',
                        l10n.botReportDeals,
                        (seat) =>
                            '${report.seats[seat.seat]!.fewestDeals ?? '–'}',
                      ),
                      row('by-time', l10n.botReportByTime, (seat) {
                        final bot = report.seats[seat.seat]!;
                        return ofText(bot.searchesEndedByTime, bot.searches);
                      }),
                    ],
                    row(
                      'tichu',
                      l10n.botReportTichu,
                      (seat) => callsText(seat, TichuCall.tichu),
                    ),
                    row(
                      'grand-tichu',
                      l10n.botReportGrandTichu,
                      (seat) => callsText(seat, TichuCall.grandTichu),
                    ),
                    row(
                      'first',
                      l10n.botReportFirst,
                      (seat) => ofText(
                        rounds
                            .where((round) => round.first == seat.seat)
                            .length,
                        rounds.length,
                      ),
                    ),
                  ],
                ),
                if (report.resumed)
                  Padding(
                    padding: const EdgeInsets.only(top: 6),
                    child: Text(
                      l10n.botReportResumed,
                      key: const Key('bot-report-resumed'),
                      style: smallText,
                    ),
                  ),
              ],
            ),
          ),
        ),
      ],
    ),
  );
});
