import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart' show Phase, seatCount;
import 'package:tichu_table/tichu_table.dart'
    show BotHolder, HumanHolder, TablePlayer;

import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../look.dart';
import 'match_controller.dart';
import 'match_table.dart';
import 'seat_panel.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'texts.dart';
import 'trick_on_table.dart';

/// What the match screen says and asks at a Bluetooth table only: the line
/// on what the table waits for, the question before a leave, and on the
/// result the waiting players and the counts of the host. A solo match has
/// no [MatchTable] and shows none of it.
///
/// The state of a seat comes from the holders of the view (INV-4).

/// The first seat that the table waits for and whose player is away, or
/// null (E03-REQ-49).
int? awaitedSeat(MatchController controller) {
  for (final seat in controller.view.seatsToAct) {
    if (controller.holders[seat] case HumanHolder(waiting: true)) return seat;
  }
  return null;
}

/// Whether [TableNotice] has something to say now.
bool hasTableNotice(MatchController controller, MatchTable? table) =>
    table != null &&
    controller.failure == null &&
    (!table.linked || awaitedSeat(controller) != null);

/// One line on the wood: the phone has no link to the table, or the table
/// waits for a player who is away. The host player also reads what to do
/// about it (E03-REQ-49, E03-REQ-56).
///
/// The line has the middle of the table. While a trick lies there, or a
/// question to the player, it lies just above the hand: [TableLayout.notice]
/// keeps the pile clear of it.
class TableNotice extends StatelessWidget {
  const TableNotice({
    super.key,
    required this.controller,
    required this.trick,
    required this.layout,
    required this.table,
  });

  final MatchController controller;
  final TrickOnTable trick;
  final TableLayout layout;
  final MatchTable table;

  /// Whether the line has the middle of the table. The text that the match
  /// shows there says less, and gives way.
  static bool inMiddle(MatchController controller, TrickOnTable trick) =>
      switch (controller.view.phase) {
        Phase.grandTichu => !controller.canDecideGrandTichu,
        Phase.exchange => !controller.isExchanging,
        _ => trick.plays.isEmpty,
      };

  /// The most width of the button "Give cards".
  static const double _giveCards = 130;

  /// The left and the right end of the line above the hand: between the
  /// buttons of the phase.
  (double, double) get _room {
    final side = layout.pile.left + 4;
    final view = controller.view;
    if (controller.dragonTargets.isNotEmpty) {
      final inset = layout.dragonInset + TableLayout.dragonWidth + 6;
      return (inset, inset);
    }
    return switch (view.phase) {
      Phase.playing when view.turn == controller.seat => (
        side,
        layout.passRight + layout.passWidth + 8,
      ),
      // "Play" for a bomb out of turn.
      Phase.playing => (side, TableLayout.margin + layout.playWidth + 8),
      Phase.exchange => (side, TableLayout.margin + _giveCards + 8),
      _ => (side, side),
    };
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final middle = inMiddle(controller, trick);
    final size = layout.noticeSize;
    final strong = middle
        ? messageStyle
        : tableText.copyWith(
            fontSize: size,
            height: 1.2,
            fontWeight: FontWeight.w700,
          );
    final seat = awaitedSeat(controller);
    final lines = [
      if (!table.linked)
        Text(
          l10n.tableNoLink,
          key: const Key('table-no-link'),
          style: strong,
          textAlign: TextAlign.center,
          maxLines: 2,
        )
      else if (seat != null) ...[
        Text(
          l10n.tableWaitsFor(
            seatName(l10n, controller, controller.positionOf(seat)),
          ),
          key: const Key('table-waits-for'),
          style: strong,
          textAlign: TextAlign.center,
          maxLines: table.isHost ? 1 : 2,
          overflow: TextOverflow.ellipsis,
        ),
        if (table.isHost)
          Text(
            l10n.tableSeatBotHint,
            key: const Key('table-seat-bot-hint'),
            style: tableText.copyWith(
              fontSize: middle ? null : size,
              height: 1.2,
            ),
            textAlign: TextAlign.center,
            maxLines: 1,
          ),
      ],
    ];
    final (left, right) = middle ? (layout.pile.left, layout.pile.left) : _room;
    const height = 56.0;
    return Positioned(
      left: left,
      right: right,
      top: middle ? layout.size.height * 0.36 - height / 2 : layout.noticeTop,
      height: middle ? height : layout.noticeHeight,
      child: IgnorePointer(
        child: Semantics(
          liveRegion: true,
          child: Column(
            mainAxisAlignment: MainAxisAlignment.center,
            children: lines,
          ),
        ),
      ),
    );
  }
}

/// Asks before the player leaves a running match of a table (E03-REQ-53).
/// True when the player leaves. A tap beside the sheet is "Stay".
Future<bool> askLeaveTable(BuildContext context, {required bool host}) async {
  final leave = await showPaper<bool>(context, (context) {
    final l10n = AppLocalizations.of(context);
    return AlertDialog(
      key: const Key('leave-question'),
      title: Text(host ? l10n.tableEndQuestion : l10n.tableLeaveQuestion),
      content: host ? null : Text(l10n.tableLeaveText),
      actionsAlignment: MainAxisAlignment.spaceBetween,
      actions: [
        SizedBox(
          height: TableLayout.buttonHeight,
          child: OutlinedButton(
            key: const Key('leave-yes'),
            onPressed: () => Navigator.of(context).pop(true),
            child: Text(host ? l10n.tableEnd : l10n.tableLeave),
          ),
        ),
        SizedBox(
          height: TableLayout.buttonHeight,
          child: FilledButton(
            key: const Key('leave-stay'),
            onPressed: () => Navigator.of(context).pop(false),
            child: Text(l10n.tableStay),
          ),
        ),
      ],
    );
  });
  return leave ?? false;
}

/// The lines of a table between the paper of a round result and its
/// buttons: the phone has no link, the table waits for a player who is
/// away, and on the host the oldest player that waits for a seat
/// (E03-REQ-57).
///
/// The result covers the seats, so the host player seats a stand-in bot
/// from a button here (E03-REQ-56).
class RoundResultNotices extends StatelessWidget {
  const RoundResultNotices({
    super.key,
    required this.controller,
    required this.table,
  });

  final MatchController controller;
  final MatchTable table;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final seat = awaitedSeat(controller);
    final player = table.isHost ? table.waitingPlayers.firstOrNull : null;
    final linked = table.linked;
    final awaited = linked && seat != null;
    // One row, so that the paper of the result keeps its room: the texts
    // one under the other, the buttons beside them.
    final both = awaited && player != null;
    Text line(String key, String text) => Text(
      text,
      key: Key(key),
      style: tableText,
      maxLines: both ? 1 : 2,
      overflow: TextOverflow.ellipsis,
    );
    return Row(
      spacing: 12,
      children: [
        Expanded(
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              if (!linked)
                line('table-no-link', l10n.tableNoLink)
              else if (seat != null)
                line(
                  'table-waits-for',
                  l10n.tableWaitsFor(
                    seatName(l10n, controller, controller.positionOf(seat)),
                  ),
                ),
              if (player != null)
                line('table-player-waits', l10n.tablePlayerWaits(player.name)),
            ],
          ),
        ),
        if (awaited && table.isHost)
          _button(
            OutlinedButton(
              key: const Key('table-seat-bot'),
              onPressed: () => showSeatInformation(
                context,
                controller,
                controller.positionOf(seat),
                table,
              ),
              child: Text(l10n.tableSeatBot),
            ),
          ),
        // The last bot of the table can have gone to another player.
        if (player != null && freeSeats(controller).isNotEmpty)
          _button(
            OutlinedButton(
              key: const Key('table-give-seat'),
              onPressed: () => askSeatFor(context, controller, table, player),
              child: Text(l10n.tableGiveSeat),
            ),
          ),
      ],
    );
  }

  Widget _button(Widget button) =>
      SizedBox(height: TableLayout.buttonHeight, child: button);
}

/// The seats of the bots of the table, from the left to the right: what a
/// new player can get. The seat of a stand-in bot stays with its player.
List<int> freeSeats(MatchController controller) => [
  for (var position = seatCount - 1; position > 0; position--)
    if (controller.holders[controller.seatAt(position)] case BotHolder(
      standInFor: null,
    ))
      controller.seatAt(position),
];

/// The host player chooses the seat of a bot for the waiting [player]
/// (E03-REQ-57). The sheet closes first; the table then does nothing when
/// the round has gone on or the player has gone.
Future<void> askSeatFor(
  BuildContext context,
  MatchController controller,
  MatchTable table,
  TablePlayer player,
) async {
  final seat = await showPaper<int>(context, (context) {
    final l10n = AppLocalizations.of(context);
    // A sheet that asks has no cross: a tap beside it closes it.
    return Dialog(
      insetPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 420),
        child: SingleChildScrollView(
          key: const Key('give-seat-sheet'),
          padding: const EdgeInsets.fromLTRB(18, 12, 18, 14),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            spacing: 8,
            children: [
              Text(
                l10n.tableGiveSeatQuestion(player.name),
                key: const Key('give-seat-title'),
                style: Theme.of(context).dialogTheme.titleTextStyle,
              ),
              for (final seat in freeSeats(controller))
                SizedBox(
                  height: TableLayout.buttonHeight,
                  child: OutlinedButton(
                    key: Key('give-seat-$seat'),
                    onPressed: () => Navigator.of(context).pop(seat),
                    child: FittedBox(
                      fit: BoxFit.scaleDown,
                      child: Text(_seatOfBot(l10n, controller, seat)),
                    ),
                  ),
                ),
            ],
          ),
        ),
      ),
    );
  });
  if (seat != null) table.seatWaitingPlayer(player.id, seat);
}

/// "Left: Rules": the place of a bot seat and the level of its bot.
String _seatOfBot(AppLocalizations l10n, MatchController controller, int seat) {
  final place = seatText(l10n, controller.positionOf(seat));
  final spec = (controller.holders[seat] as BotHolder).spec;
  return '$place: ${botLevelName(l10n, spec.level, spec.botId)}';
}

/// What the host player reads at the match result: the drops and the
/// rejoins of the match (E03-REQ-54), and after how many seconds 4 players
/// were seated (OKR-6).
class MatchCounts extends StatelessWidget {
  const MatchCounts({super.key, required this.table});

  final MatchTable table;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final seated = table.seatedAfter;
    return Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.end,
      children: [
        Text(
          l10n.tableDrops(table.drops, table.rejoins),
          key: const Key('table-drops'),
          style: tableText,
          textAlign: TextAlign.end,
        ),
        if (seated != null)
          Text(
            // Rounded up: a text at a bound of OKR-6 says that the time is
            // not above the bound.
            l10n.tableSeatedAfter(
              (seated.inMicroseconds / Duration.microsecondsPerSecond).ceil(),
            ),
            key: const Key('table-seated-after'),
            style: tableText,
            textAlign: TextAlign.end,
          ),
      ],
    );
  }
}

/// The buttons of the seat sheet with which the host player seats a
/// stand-in bot: one for each level of the table (E03-REQ-56).
class StandInLevels extends StatelessWidget {
  const StandInLevels({super.key, required this.levels, required this.onLevel});

  final List<BotLevel> levels;
  final ValueChanged<BotLevel> onLevel;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    return Wrap(
      spacing: 8,
      runSpacing: 8,
      children: [
        for (final level in levels)
          SizedBox(
            height: TableLayout.buttonHeight,
            child: OutlinedButton(
              key: Key('stand-in-${level.level}'),
              onPressed: () => onLevel(level),
              child: Text(botLevelName(l10n, level.level, level.botId)),
            ),
          ),
      ],
    );
  }
}
