import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart' show BotHolder, BotReport;

import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import 'match_controller.dart';
import 'styles.dart';
import 'texts.dart';

/// A bot seat of the match with the name of its place on the screen and of
/// its bot level.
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
        level: botLevelName(l10n, spec.level, spec.botId),
      ),
];

/// The line of the match result that names the bot level of each bot seat
/// (E02-REQ-19): "Bots: Left Rules · Partner Rules · Right Rules". Null
/// for a match with no bot seat.
String? botLevelsText(AppLocalizations l10n, MatchController controller) {
  final seats = botSeatsOf(l10n, controller);
  if (seats.isEmpty) return null;
  return l10n.resultBots(
    [for (final seat in seats) l10n.resultBotSeat(seat.place, seat.level)]
        .join(' · '),
  );
}

/// Opens the bot report (E02-REQ-11): a dialog with one column for each
/// bot seat and the rows "Level", "Longest move" and "Faults".
///
/// One more row, "Fewest deals", shows when the report holds the number
/// for a seat: the fewest card distributions that the search bot of the
/// seat played out for one move (OKR-4). A seat with no number has "–"
/// there.
///
/// [report] comes from the game session (AD-6). After "Continue" the
/// session counts from there, and the dialog says so in one more line.
Future<void> showBotReport(
  BuildContext context,
  MatchController controller,
  BotReport report,
) => showDialog<void>(
  context: context,
  builder: (context) {
    final l10n = AppLocalizations.of(context);
    final seats = [
      for (final seat in botSeatsOf(l10n, controller))
        if (report.seats.containsKey(seat.seat)) seat,
    ];
    final withDeals = seats.any(
      (seat) => report.seats[seat.seat]!.fewestDeals != null,
    );

    // Room between 2 columns: 2 long level names do not run together.
    Widget cell(Widget child) =>
        Padding(padding: const EdgeInsets.only(left: 8), child: child);

    // [id] names the row in the keys of its values.
    TableRow row(
      String id,
      String label,
      String Function(BotSeat seat) value,
    ) => TableRow(
      children: [
        Text(label, style: smallText),
        for (final seat in seats)
          cell(
            Text(
              value(seat),
              key: Key('report-$id-${seat.seat}'),
              style: strongText,
              textAlign: TextAlign.end,
            ),
          ),
      ],
    );

    // A dialog is outside the match screen: it limits the font of the
    // phone itself, as the screen does.
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: AlertDialog(
        key: const Key('bot-report-dialog'),
        // A phone in landscape is low: the dialog uses most of its height.
        insetPadding: const EdgeInsets.symmetric(horizontal: 24, vertical: 12),
        title: Text(l10n.botReport),
        content: SizedBox(
          width: 360,
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Table(
                  columnWidths: const {0: FlexColumnWidth(1.6)},
                  defaultColumnWidth: const FlexColumnWidth(),
                  children: [
                    TableRow(
                      children: [
                        const SizedBox.shrink(),
                        for (final seat in seats)
                          cell(
                            Text(
                              seat.place,
                              style: smallText,
                              textAlign: TextAlign.end,
                            ),
                          ),
                      ],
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
                    padding: const EdgeInsets.only(top: 8),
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
        actions: [
          TextButton(
            key: const Key('bot-report-close'),
            onPressed: () => Navigator.of(context).pop(),
            child: Text(l10n.botReportClose),
          ),
        ],
      ),
    );
  },
);
