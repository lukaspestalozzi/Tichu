import 'package:material_ui/material_ui.dart';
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

/// Opens the bot report (E02-REQ-11): a sheet with one column for each
/// bot seat and the rows "Level", "Longest move" and "Faults".
///
/// One more row, "Fewest deals", shows when the report holds the number
/// for a seat: the fewest card distributions that the search bot of the
/// seat played out for one move (OKR-4). A seat with no number has "–"
/// there.
///
/// [report] comes from the game session (AD-6). After "Continue" the
/// session counts from there, and the sheet says so in one more line.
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
                    line(
                      const SizedBox.shrink(),
                      (seat) => Text(
                        seat.place,
                        style: sheetText.copyWith(fontWeight: FontWeight.w700),
                        textAlign: TextAlign.end,
                      ),
                    ),
                    row('level', l10n.botReportLevel, (seat) => seat.level),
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
                    if (withDeals)
                      row(
                        'deals',
                        l10n.botReportDeals,
                        (seat) =>
                            '${report.seats[seat.seat]!.fewestDeals ?? '–'}',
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
