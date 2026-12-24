import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show BotHolder, HumanHolder;

import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../look.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'match_table.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'table_notices.dart';
import 'texts.dart';
import 'trick_on_table.dart';

/// What the player may see of another seat, on the wood: its name, the
/// number of its cards, its call, "passes" or its finish place, and its won
/// tricks (E05-REQ-26). The name of the seat at turn lies on ochre. A tap
/// on the seat opens [showSeatInformation].
///
/// The seat shows no hand card: the view of the game session holds none
/// (E01-REQ-29).
///
/// At a Bluetooth table the seat also shows that it waits for its player
/// (E03-REQ-49), and the name of a stand-in bot is "Bot for" its player
/// (E03-REQ-50). Names are longer there: a long one is cut, and no text
/// gets smaller than 14.
class SeatPlate extends StatelessWidget {
  const SeatPlate({
    super.key,
    required this.controller,
    required this.trick,
    required this.position,
    required this.layout,
    this.table,
  });

  final MatchController controller;
  final TrickOnTable trick;
  final TableLayout layout;

  /// The Bluetooth table, or null for a solo match.
  final MatchTable? table;

  /// The place on the screen, see [MatchController.seatAt]: 1, 2 or 3.
  final int position;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final view = controller.view;
    final seat = controller.seatAt(position);
    final atTurn = view.turn == seat;
    final holder = controller.holders[seat];
    final atTable = table != null;
    // A row of the partner on a small phone has the height of 2 small
    // lines.
    final small = position == 2 && layout.narrow;
    final standIn = holder is BotHolder && holder.standInFor != null;
    final state = seatState(
      l10n,
      view,
      seat,
      waiting: holder is HumanHolder && holder.waiting,
    );
    final name = _NamePlate(
      key: Key('seat-$seat-name'),
      name: seatName(l10n, controller, position),
      atTurn: atTurn,
      // "Bot for" has a line of its own, or the name would have no room.
      // On a small phone the call of the partner leaves little room too.
      twoLines: small && atTable
          ? (standIn || view.calls[seat] != TichuCall.none ? _smallLine : null)
          : standIn && position != 2
          ? _line
          : null,
      maxWidth: atTable
          ? _nameWidth(context, state: state != null)
          : TableLayout.seatWidth,
    );
    final won = WonTricks(controller: controller, trick: trick, seat: seat);
    final count = CardsLeft(
      key: Key('seat-$seat-count'),
      count: view.cardCounts[seat],
    );
    var call = seatCall(l10n, view, seat);
    if (atTable && call != null && (position != 2 || small)) {
      // "Grand Tichu" takes 2 lines.
      call = ConstrainedBox(
        constraints: BoxConstraints(
          maxWidth: small ? 64 : TableLayout.seatWidth,
        ),
        child: seatCall(l10n, view, seat, style: small ? _smallCall : _call),
      );
    }
    return Semantics(
      button: true,
      child: GestureDetector(
        key: Key('seat-$seat'),
        behavior: HitTestBehavior.opaque,
        onTap: () => showSeatInformation(context, controller, position, table),
        child: position == 2
            ? FittedBox(
                fit: BoxFit.scaleDown,
                child: Row(
                  mainAxisSize: MainAxisSize.min,
                  spacing: 8,
                  children: [won, name, count, ?call, ?state],
                ),
              )
            : FittedBox(
                fit: BoxFit.scaleDown,
                alignment: position == 3
                    ? Alignment.topLeft
                    : Alignment.topRight,
                child: Column(
                  mainAxisSize: MainAxisSize.min,
                  crossAxisAlignment: position == 3
                      ? CrossAxisAlignment.start
                      : CrossAxisAlignment.end,
                  children: [
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      spacing: 8,
                      children: position == 3 ? [name, won] : [won, name],
                    ),
                    Row(
                      mainAxisSize: MainAxisSize.min,
                      spacing: 8,
                      children: position == 3
                          ? [count, ?state]
                          : [?state, count],
                    ),
                    ?call,
                  ],
                ),
              ),
      ),
    );
  }

  /// The width of the name at a Bluetooth table: what the other texts of
  /// its row leave when the seat gets no smaller than its texts of 16 at a
  /// height of 14. The names of a solo match are short.
  double _nameWidth(BuildContext context, {required bool state}) {
    final view = controller.view;
    final seat = controller.seatAt(position);
    final won = view.tricks.any((trick) => trick.takenBy == seat) ? 27 : 0;
    final scaler = MediaQuery.textScalerOf(context);
    if (position != 2) {
      return TableLayout.seatWidth * scaler.scale(16) / 14 - won - 8;
    }
    final narrow = layout.narrow;
    final texts = [
      30, // the number of cards
      if (view.calls[seat] != TichuCall.none) narrow ? 66 : 135,
      if (state) 41,
    ];
    final room = layout.partnerHalf * 2 * scaler.scale(narrow ? 14 : 16) / 14;
    return math.max(
      32,
      room -
          won -
          8 -
          texts.fold(0.0, (sum, w) => sum + scaler.scale(w + 0.0) + 8),
    );
  }
}

/// The 2 lines of a stand-in bot, and of "Grand Tichu" at a Bluetooth
/// table.
const TextStyle _line = TextStyle(
  fontSize: 16,
  height: 1,
  fontWeight: FontWeight.w700,
);
const TextStyle _smallLine = TextStyle(
  fontSize: 14,
  height: 1,
  fontWeight: FontWeight.w700,
);
final TextStyle _call = callStyle.copyWith(fontSize: 16, height: 0.95);
final TextStyle _smallCall = callStyle.copyWith(fontSize: 14, height: 1);

/// The call of [seat], or null.
Widget? seatCall(
  AppLocalizations l10n,
  SeatView view,
  int seat, {
  TextStyle style = callStyle,
}) {
  final call = view.calls[seat];
  if (call == TichuCall.none) return null;
  return Text(callText(l10n, call), key: Key('seat-$seat-call'), style: style);
}

/// The finish place of [seat], or "waits" for a seat that is [waiting] for
/// its player (E03-REQ-49), or "passes", or null.
Widget? seatState(
  AppLocalizations l10n,
  SeatView view,
  int seat, {
  bool waiting = false,
}) {
  final place = view.finishOrder.indexOf(seat) + 1;
  if (place > 0) {
    return Text(
      l10n.finishPlace(place),
      key: Key('seat-$seat-place'),
      style: tableText,
    );
  }
  if (waiting) {
    return Text(l10n.seatWaits, key: Key('seat-$seat-waits'), style: tableText);
  }
  if (!view.passes.contains(seat)) return null;
  return Text(l10n.passed, key: Key('passed-seat-$seat'), style: tableText);
}

/// The name of the seat at [position], with the name of a human who holds
/// it. A stand-in bot is "Bot for" the player whose seat it holds.
String seatName(
  AppLocalizations l10n,
  MatchController controller,
  int position,
) => switch (controller.holders[controller.seatAt(position)]) {
  HumanHolder(:final name) when name.isNotEmpty => name,
  BotHolder(standInFor: final name?) when name.isNotEmpty => l10n.seatBotFor(
    name,
  ),
  _ => seatText(l10n, position),
};

class _NamePlate extends StatelessWidget {
  const _NamePlate({
    super.key,
    required this.name,
    required this.atTurn,
    required this.maxWidth,
    this.twoLines,
  });

  final String name;
  final bool atTurn;
  final double maxWidth;

  /// The style of a name on 2 lines, or null for a name on one line.
  final TextStyle? twoLines;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    return Semantics(
      label: atTurn ? '$name, ${l10n.atTurn}' : name,
      excludeSemantics: true,
      child: Container(
        constraints: BoxConstraints(maxWidth: maxWidth),
        // A name on 2 lines fills the height of its row: the mark of the
        // turn adds no height, or the whole seat would get smaller.
        padding: atTurn
            ? (twoLines == null
                  ? const EdgeInsets.fromLTRB(9, 2, 9, 3)
                  : const EdgeInsets.symmetric(horizontal: 9))
            : EdgeInsets.symmetric(vertical: twoLines == null ? 2 : 0),
        decoration: BoxDecoration(
          color: atTurn ? Look.ochre : null,
          borderRadius: BorderRadius.circular(5),
        ),
        child: Text(
          name,
          style: (twoLines ?? nameStyle).copyWith(
            color: atTurn ? Look.ink : null,
          ),
          maxLines: twoLines == null ? 1 : 2,
          overflow: TextOverflow.ellipsis,
        ),
      ),
    );
  }
}

/// A small card back with the number of cards in the hand of a seat.
class CardsLeft extends StatelessWidget {
  const CardsLeft({super.key, required this.count});

  final int count;

  @override
  Widget build(BuildContext context) => Semantics(
    label: AppLocalizations.of(context).cardCount(count),
    excludeSemantics: true,
    child: Row(
      mainAxisSize: MainAxisSize.min,
      spacing: 5,
      children: [
        Container(
          width: 11,
          height: 16,
          decoration: BoxDecoration(
            color: Look.ochreDark,
            borderRadius: BorderRadius.circular(2),
            border: Border.all(color: Look.paper, width: 1.5),
          ),
        ),
        Text('$count', style: tableText),
      ],
    ),
  );
}

/// The won tricks of a seat: a small pile of face-down cards. Nothing for
/// a seat with no trick.
class WonTricks extends StatelessWidget {
  const WonTricks({
    super.key,
    required this.controller,
    required this.trick,
    required this.seat,
  });

  final MatchController controller;
  final TrickOnTable trick;
  final int seat;

  /// More tricks do not make the pile higher.
  static const int _most = 4;
  static const double _cardWidth = 18;

  @override
  Widget build(BuildContext context) {
    // A trick that still lies on the table is not here yet.
    final count = controller.view.tricks.indexed
        .where((each) => each.$2.takenBy == seat && trick.hasArrived(each.$1))
        .length;
    if (count == 0) return const SizedBox.shrink();
    final shown = math.min(count, _most);
    return Semantics(
      key: Key('won-$seat'),
      label: AppLocalizations.of(context).wonTricks(count),
      child: SizedBox(
        width: _cardWidth + 3.0 * (shown - 1),
        height: CardFace.heightFor(_cardWidth),
        child: Stack(
          clipBehavior: Clip.none,
          children: [
            for (var i = 0; i < shown; i++)
              Positioned(
                left: i * 3,
                top: i * -1.5,
                child: const CardBack(width: _cardWidth),
              ),
          ],
        ),
      ),
    );
  }
}

/// Opens a small sheet beside the seat at [position]: who holds it, and
/// for a bot its level and what it may know (INV-2, E05-REQ-29). A tap
/// anywhere closes it.
///
/// For a seat that waits for its player the sheet says so, and on the
/// phone of the host player of [table] it offers a stand-in bot of each
/// level (E03-REQ-56). The sheet closes before the bot gets the seat; a
/// player who is back by then keeps it.
Future<void> showSeatInformation(
  BuildContext context,
  MatchController controller,
  int position, [
  MatchTable? table,
]) async {
  final seat = controller.seatAt(position);
  final holder = controller.holders[seat];
  final waiting = holder is HumanHolder && holder.waiting;
  final offers = waiting && table != null && table.isHost;
  final width = offers ? _offerWidth : _sheetWidth;
  final level = await showDialog<BotLevel>(
    context: context,
    // The table behind a sheet that asks something is darker.
    barrierColor: offers ? Look.shade : const Color(0x00000000),
    builder: (context) {
      final l10n = AppLocalizations.of(context);
      final sheet = OnPaper(
        child: GestureDetector(
          behavior: HitTestBehavior.opaque,
          onTap: () => Navigator.of(context).pop(),
          child: SafeArea(
            child: LayoutBuilder(
              builder: (context, constraints) {
                final layout = TableLayout(constraints.biggest);
                const aside = TableLayout.margin + TableLayout.seatWidth + 8;
                return Stack(
                  children: [
                    Positioned(
                      left: switch (position) {
                        1 => null,
                        2 => layout.size.width / 2 - width / 2,
                        _ => aside,
                      },
                      right: position == 1 ? aside : null,
                      top: position == 2 ? 40 : layout.seatTop - 8,
                      child: Container(
                        key: Key('seat-$seat-information'),
                        width: width,
                        padding: const EdgeInsets.fromLTRB(16, 12, 16, 14),
                        decoration: sheetDecoration,
                        child: Column(
                          mainAxisSize: MainAxisSize.min,
                          crossAxisAlignment: CrossAxisAlignment.start,
                          spacing: 6,
                          children: [
                            Text(
                              seatName(l10n, controller, position),
                              style: paperTheme.textTheme.titleMedium,
                            ),
                            if (holder is BotHolder)
                              Text(
                                '${l10n.botAtSeat(botLevelName(l10n, holder.spec.level, holder.spec.botId))} '
                                '${informationText(l10n, holder.spec.information)}',
                                style: tableText,
                              ),
                            if (waiting)
                              Text(
                                l10n.seatAway,
                                key: Key('seat-$seat-away'),
                                style: tableText,
                              ),
                            if (offers) ...[
                              Text(l10n.seatStandInQuestion, style: tableText),
                              StandInLevels(
                                levels: table.levels,
                                onLevel: Navigator.of(context).pop,
                              ),
                            ],
                          ],
                        ),
                      ),
                    ),
                  ],
                );
              },
            ),
          ),
        ),
      );
      // The levels fit a small phone with the font limit of the screen.
      return table == null
          ? sheet
          : MediaQuery.withClampedTextScaling(
              maxScaleFactor: 1.15,
              child: sheet,
            );
    },
  );
  if (level != null) table?.seatStandIn(seat, level);
}

const double _sheetWidth = 250;

/// The sheet with the levels of a stand-in bot: 2 rows of buttons.
const double _offerWidth = 360;

/// The cards of [combination] in the order of the table: by rank, with
/// the Mah Jong as the 1 and the Phoenix at the rank that it stands for.
/// The engine holds the cards by id, with the special cards at the end.
List<Card> cardsInPlayOrder(Combination combination) {
  int place(Card card) {
    if (card == Card.mahJong) return 2;
    if (card == Card.phoenix) {
      final rank = combination.phoenixRank;
      // After the suit cards of its rank. A Phoenix single has no rank.
      return rank == null ? 1000 : rank * 2 + 1;
    }
    return card.isSuited ? card.rank * 2 : 1000;
  }

  return [...combination.cards]..sort((a, b) {
    final byPlace = place(a) - place(b);
    return byPlace != 0 ? byPlace : a.compareTo(b);
  });
}

/// Cards in a row that overlap when the room is tight.
class CardFan extends StatelessWidget {
  const CardFan({
    super.key,
    required this.cards,
    required this.cardWidth,
    this.maxWidth = double.infinity,
  });

  final List<Card> cards;
  final double cardWidth;
  final double maxWidth;

  /// The part of a card width from one card to the next when the room is
  /// no limit.
  static const double looseStep = 0.58;

  @override
  Widget build(BuildContext context) {
    final count = cards.length;
    var step = cardWidth * looseStep;
    if (count > 1) {
      step = math.min(step, (maxWidth - cardWidth) / (count - 1));
    }
    // The part of a card that the next card leaves in view.
    final inView = cardWidth > 0
        ? math.min(1.0, math.max(0.0, step / cardWidth))
        : 1.0;
    return SizedBox(
      width: cardWidth + step * (count - 1),
      height: CardFace.heightFor(cardWidth),
      child: Stack(
        children: [
          for (var i = 0; i < count; i++)
            Positioned(
              left: i * step,
              top: 0,
              child: CardFace(
                card: cards[i],
                width: cardWidth,
                inView: i == count - 1 ? 1 : inView,
              ),
            ),
        ],
      ),
    );
  }
}
