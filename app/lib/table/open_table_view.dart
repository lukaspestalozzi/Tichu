import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart' show seatCount;

import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../look.dart';
import '../match/sheet.dart';
import '../match/styles.dart';
import '../match/texts.dart';
import '../solo.dart';
import 'table_controller.dart';

/// The open table before the match, on the wood (E03-REQ-43): the 4 seats
/// around the table as the match shows them, the own seat at the bottom,
/// each with the name of its player or the level of its bot, and a column
/// at the right with the target points and the buttons.
///
/// On the phone of the host a tap on a seat opens a sheet that swaps the
/// seat with another one (E03-REQ-06) and, for an empty seat, chooses the
/// level of its bot (E03-REQ-41); the target points are a menu
/// (E03-REQ-40), and "Start match" starts the match (E03-REQ-44). On the
/// phone of a joiner a tap on a bot seat shows what the bot is and what it
/// may know (E03-REQ-46, INV-2).
///
/// A player with no seat, at a table whose match runs, reads one line: the
/// host can give a seat between rounds, or no bot is left whose seat it
/// could give (E03-REQ-57).
class OpenTableView extends StatelessWidget {
  const OpenTableView({super.key, required this.controller});

  final TableController controller;

  /// The width of the column of buttons, as on the home screen.
  static const double side = 184;

  /// The height of a button and the least height of a tap target.
  static const double button = 44;

  @override
  Widget build(BuildContext context) => ListenableBuilder(
    listenable: controller,
    builder: (context, _) {
      final l10n = AppLocalizations.of(context);
      final theme = Theme.of(context).textTheme;
      final seating = controller.seating;
      final own = controller.seat;
      final leave = SizedBox(
        height: button,
        child: OutlinedButton(
          key: const Key('table-leave'),
          onPressed: controller.leaveTable,
          child: Text(l10n.tableLeave),
        ),
      );
      if (seating == null || own == null) {
        return Padding(
          key: const Key('open-table'),
          padding: const EdgeInsets.all(12),
          child: Row(
            children: [
              Expanded(
                child: Center(
                  child: Text(
                    seating != null && seating.emptySeats.isEmpty
                        ? l10n.tableNoSeat
                        : l10n.tableWaiting,
                    key: const Key('table-waiting'),
                    textAlign: TextAlign.center,
                    style: messageStyle,
                  ),
                ),
              ),
              const SizedBox(width: 12),
              SizedBox(
                width: side,
                child: Center(child: leave),
              ),
            ],
          ),
        );
      }
      final host = controller.isHost;
      final target = controller.targetPoints;
      return Padding(
        key: const Key('open-table'),
        padding: const EdgeInsets.all(12),
        child: Row(
          children: [
            Expanded(
              child: Stack(
                children: [
                  for (var place = 0; place < seatCount; place++)
                    Align(
                      alignment: const [
                        Alignment.bottomCenter,
                        Alignment.centerRight,
                        Alignment.topCenter,
                        Alignment.centerLeft,
                      ][place],
                      child: FractionallySizedBox(
                        // The 2 seats at the sides share the width.
                        widthFactor: place.isEven ? 1 : 0.48,
                        child: _Seat(
                          controller: controller,
                          seat: (own + place) % seatCount,
                          place: place,
                        ),
                      ),
                    ),
                ],
              ),
            ),
            const SizedBox(width: 12),
            SizedBox(
              width: side,
              child: Center(
                child: SingleChildScrollView(
                  child: Column(
                    mainAxisSize: MainAxisSize.min,
                    crossAxisAlignment: CrossAxisAlignment.stretch,
                    children: [
                      if (host) ...[
                        Text(
                          l10n.tableHint,
                          key: const Key('table-hint'),
                          style: theme.bodyLarge,
                        ),
                        const SizedBox(height: 10),
                        if (target != null) ...[
                          _TargetButton(controller: controller, target: target),
                          const SizedBox(height: 8),
                        ],
                        SizedBox(
                          height: button,
                          child: FilledButton(
                            key: const Key('table-start'),
                            onPressed: controller.canStart
                                ? controller.startMatch
                                : null,
                            child: Text(l10n.tableStart),
                          ),
                        ),
                      ] else ...[
                        if (target != null) ...[
                          Text(
                            l10n.tableTarget(target),
                            key: const Key('table-target-text'),
                            style: theme.bodyLarge,
                          ),
                          const SizedBox(height: 6),
                        ],
                        Text(
                          l10n.tableHostStarts,
                          key: const Key('table-host-starts'),
                          style: theme.bodyLarge,
                        ),
                        if (!controller.linked) ...[
                          const SizedBox(height: 6),
                          Text(
                            l10n.tableNotLinked,
                            key: const Key('table-not-linked'),
                            style: theme.bodyLarge,
                          ),
                        ],
                      ],
                      const SizedBox(height: 8),
                      leave,
                    ],
                  ),
                ),
              ),
            ),
          ],
        ),
      );
    },
  );
}

/// The name of the holder of [seat] as the open table shows it: the name
/// of its player, "Bot: Rules" for an empty seat with a bot, or "Free".
String _holderName(
  AppLocalizations l10n,
  TableController controller,
  int seat,
) {
  if (controller.seating?.seats[seat] case final player?) return player.name;
  final level = controller.levelOf(seat);
  return level == null
      ? l10n.tableFreeSeat
      : l10n.tableBot(botLevelName(l10n, level.level, level.botId));
}

/// One seat of the open table: 2 lines on the wood, in the manner of the
/// seat plates of the match.
class _Seat extends StatelessWidget {
  const _Seat({
    required this.controller,
    required this.seat,
    required this.place,
  });

  final TableController controller;
  final int seat;

  /// The place on the screen: 0 for the own seat at the bottom, 1 right,
  /// 2 top, 3 left, as `seatText` counts.
  final int place;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final held = controller.seating?.seats[seat] != null;
    final bot = !held && controller.botOf(seat) != null;
    // The host changes every seat. A joiner reads what a bot is.
    final open = controller.isHost || bot;
    // The seats at the sides stand at the edges of the table, as in the
    // match.
    final align = switch (place) {
      1 => TextAlign.right,
      3 => TextAlign.left,
      _ => TextAlign.center,
    };
    return Semantics(
      button: open,
      child: GestureDetector(
        key: Key('table-seat-$seat'),
        behavior: HitTestBehavior.opaque,
        onTap: open ? () => _showSeatSheet(context, controller, seat) : null,
        child: ConstrainedBox(
          constraints: const BoxConstraints(minHeight: 48),
          child: Column(
            mainAxisSize: MainAxisSize.min,
            mainAxisAlignment: MainAxisAlignment.center,
            crossAxisAlignment: switch (place) {
              1 => CrossAxisAlignment.end,
              3 => CrossAxisAlignment.start,
              _ => CrossAxisAlignment.center,
            },
            children: [
              // A long name takes 2 lines: it stays readable.
              Text(
                _holderName(l10n, controller, seat),
                key: Key('table-seat-$seat-name'),
                textAlign: align,
                maxLines: 2,
                overflow: TextOverflow.ellipsis,
                style: nameStyle,
              ),
              Text(
                switch (place) {
                  0 => l10n.tableYou,
                  2 => l10n.tablePartner,
                  _ => l10n.tableOpponent,
                },
                key: Key('table-seat-$seat-team'),
                textAlign: align,
                style: tableText,
              ),
            ],
          ),
        ),
      ),
    );
  }
}

/// The target points of the host: a button that opens the menu of the
/// choices of the level screen (E03-REQ-40).
class _TargetButton extends StatelessWidget {
  const _TargetButton({required this.controller, required this.target});

  final TableController controller;
  final int target;

  Future<void> _choose(BuildContext context) async {
    final box = context.findRenderObject()! as RenderBox;
    final overlay =
        Navigator.of(context).overlay!.context.findRenderObject()! as RenderBox;
    final at = box.localToGlobal(Offset.zero, ancestor: overlay);
    final points = await showMenu<int>(
      context: context,
      position: RelativeRect.fromRect(
        at & box.size,
        Offset.zero & overlay.size,
      ),
      items: [
        for (final points in targetPointsChoices)
          PopupMenuItem(
            key: Key('table-target-$points'),
            value: points,
            height: OpenTableView.button,
            // The menu is outside the screen: it limits the font of the
            // phone itself, as the screen does.
            child: MediaQuery.withClampedTextScaling(
              maxScaleFactor: 1.15,
              child: Semantics(
                selected: points == target,
                child: Text('$points'),
              ),
            ),
          ),
      ],
    );
    if (points != null) controller.setTargetPoints(points);
  }

  @override
  Widget build(BuildContext context) => SizedBox(
    height: OpenTableView.button,
    child: OutlinedButton(
      key: const Key('table-target'),
      onPressed: () => _choose(context),
      child: FittedBox(
        fit: BoxFit.scaleDown,
        child: Text(
          AppLocalizations.of(context).tableTarget(target),
          key: const Key('table-target-text'),
        ),
      ),
    ),
  );
}

/// The sheet of the seat [seat] of the open table.
///
/// A bot seat names its level, how it plays, what the bot may know and its
/// limits, from the bot specification of the host (INV-2, E03-REQ-46). On
/// the phone of the host the sheet asks: the level of an empty seat, and
/// the seat to swap with. A sheet that asks has no cross; a tap beside it
/// closes it.
Future<void> _showSeatSheet(
  BuildContext context,
  TableController controller,
  int seat,
) => showPaper<void>(
  context,
  (context) => ListenableBuilder(
    listenable: controller,
    builder: (context, _) => _SeatSheet(controller: controller, seat: seat),
  ),
);

class _SeatSheet extends StatelessWidget {
  const _SeatSheet({required this.controller, required this.seat});

  final TableController controller;
  final int seat;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final seating = controller.seating;
    final own = controller.seat;
    final host = controller.isHost;
    final held = seating?.seats[seat] != null;
    final level = held ? null : controller.levelOf(seat);
    final plays = level?.plays(l10n) ?? '';
    final content = Column(
      mainAxisSize: MainAxisSize.min,
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Padding(
          padding: EdgeInsets.only(right: host ? 0 : ShowSheet.cross),
          child: Text(
            _holderName(l10n, controller, seat),
            key: const Key('seat-sheet-title'),
            style: Theme.of(context).dialogTheme.titleTextStyle,
          ),
        ),
        if (level != null) ...[
          const SizedBox(height: 6),
          if (plays.isNotEmpty)
            Text(plays, key: const Key('seat-sheet-plays'), style: sheetText),
          Text(
            informationText(l10n, level.information),
            key: const Key('seat-sheet-information'),
            style: sheetText,
          ),
          if (level.deals case final deals?)
            if (level.budget case final budget?)
              Text(
                l10n.tableLimits(deals, budgetText(l10n, budget)),
                key: const Key('seat-sheet-limits'),
                style: sheetText,
              ),
        ],
        if (host && seating != null && own != null) ...[
          if (!held) ...[
            const SizedBox(height: 10),
            Text(l10n.tableBotLevel, style: strongText),
            const SizedBox(height: 6),
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                for (final choice in controller.levels)
                  SizedBox(
                    height: OpenTableView.button,
                    child: OutlinedButton(
                      key: Key('seat-level-${choice.level}'),
                      // The level of the seat is the dark one.
                      style:
                          level != null &&
                              choice.level == level.level &&
                              choice.botId == level.botId
                          ? OutlinedButton.styleFrom(
                              backgroundColor: Look.ink,
                              foregroundColor: Look.paper,
                            )
                          : null,
                      onPressed: () {
                        Navigator.of(context).pop();
                        controller.setLevel(seat, choice);
                      },
                      child: Text(
                        botLevelName(l10n, choice.level, choice.botId),
                      ),
                    ),
                  ),
              ],
            ),
          ],
          const SizedBox(height: 10),
          Text(l10n.tableSwapWith, style: strongText),
          const SizedBox(height: 6),
          Wrap(
            spacing: 8,
            runSpacing: 8,
            children: [
              for (var place = 0; place < seatCount; place++)
                // A swap of 2 empty seats changes nothing.
                if ((own + place) % seatCount case final other
                    when other != seat &&
                        (held || seating.seats[other] != null))
                  SizedBox(
                    height: OpenTableView.button,
                    child: OutlinedButton(
                      key: Key('seat-swap-$other'),
                      // The sheet goes first: the new seating closes
                      // every sheet that is still open.
                      onPressed: () {
                        Navigator.of(context).pop();
                        controller.swapSeats(seat, other);
                      },
                      // The place of the seat on the screen, and who
                      // holds it: 2 seats can have the same bot level.
                      child: Column(
                        mainAxisSize: MainAxisSize.min,
                        children: [
                          Text(
                            seatText(l10n, place),
                            style: const TextStyle(
                              fontSize: 14,
                              height: 1.1,
                              fontWeight: FontWeight.w500,
                            ),
                          ),
                          Text(
                            _holderName(l10n, controller, other),
                            style: const TextStyle(height: 1.15),
                          ),
                        ],
                      ),
                    ),
                  ),
            ],
          ),
        ],
      ],
    );
    if (!host) {
      return ShowSheet(
        key: const Key('seat-sheet'),
        closeKey: const Key('seat-sheet-close'),
        maxWidth: 420,
        child: content,
      );
    }
    return Dialog(
      key: const Key('seat-sheet'),
      // A phone in landscape is low: a sheet may use most of the screen.
      insetPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
      child: ConstrainedBox(
        constraints: const BoxConstraints(maxWidth: 520),
        child: SingleChildScrollView(
          padding: const EdgeInsets.fromLTRB(18, 12, 18, 14),
          child: content,
        ),
      ),
    );
  }
}
