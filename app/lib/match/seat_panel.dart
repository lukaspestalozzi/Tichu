import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart' show BotHolder, HumanHolder;

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'styles.dart';
import 'texts.dart';

/// What the player may see of one seat: who holds it, what a bot at the
/// seat may know (INV-2), the number of cards, the call, the finish place
/// and a mark for the seat at turn. The last play of the seat lies in front
/// of the panel, see `SeatPlay`.
///
/// The panel of another seat shows no hand card of that seat: the view of
/// the game session holds none (E01-REQ-29).
class SeatPanel extends StatelessWidget {
  const SeatPanel({
    super.key,
    required this.controller,
    required this.position,
    this.wide = false,
  });

  final MatchController controller;

  /// The place on the screen, see [MatchController.seatAt].
  final int position;

  /// True for a panel that is wider than high: the partner at the top and
  /// the player at the bottom.
  final bool wide;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final colors = paperTheme.colorScheme;
    final view = controller.view;
    final seat = controller.seatAt(position);
    final holder = controller.holders[seat];
    final atTurn = view.turn == seat;
    final call = view.calls[seat];
    final place = view.finishOrder.indexOf(seat) + 1;

    final name = switch (holder) {
      _ when position == 0 => seatText(l10n, 0),
      BotHolder() => '${seatText(l10n, position)} · ${l10n.holderBot}',
      HumanHolder(:final name) when name.isEmpty => seatText(l10n, position),
      HumanHolder(:final name) => '${seatText(l10n, position)} · $name',
    };
    final facts = <Widget>[
      Text(
        name,
        key: Key('seat-$seat-name'),
        style: strongText,
        maxLines: 1,
        overflow: TextOverflow.ellipsis,
      ),
      if (position != 0)
        Text(
          l10n.cardCount(view.cardCounts[seat]),
          key: Key('seat-$seat-count'),
          style: smallText,
        ),
      if (call != TichuCall.none)
        Text(
          callText(l10n, call),
          key: Key('seat-$seat-call'),
          style: strongText.copyWith(color: colors.error),
        ),
      if (place > 0)
        Text(
          l10n.finishPlace(place),
          key: Key('seat-$seat-place'),
          style: smallText,
        ),
      if (atTurn)
        Text(l10n.atTurn, key: Key('seat-$seat-turn'), style: strongText),
    ];
    final information = holder is BotHolder
        ? Text(
            informationText(l10n, holder.spec.information),
            key: Key('seat-$seat-information'),
            style: smallText.copyWith(color: colors.onSurfaceVariant),
            // INV-2: this text is never cut. A side panel gives it every
            // line that it needs; the wide panel shrinks it to one line.
            maxLines: wide ? 1 : null,
          )
        : null;

    return OnPaper(
      child: Container(
        key: Key('seat-$seat'),
        margin: const EdgeInsets.all(2),
        padding: const EdgeInsets.symmetric(horizontal: 6, vertical: 3),
        clipBehavior: Clip.hardEdge,
        decoration: BoxDecoration(
          color: atTurn ? colors.primaryContainer : colors.surfaceContainerLow,
          borderRadius: BorderRadius.circular(4),
          border: Border.all(
            color: atTurn ? colors.primary : colors.outlineVariant,
            width: atTurn ? 2 : 1,
          ),
        ),
        child: wide
            ? SingleChildScrollView(
                physics: const NeverScrollableScrollPhysics(),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: information == null
                      ? [Wrap(spacing: 10, children: facts)]
                      : [
                          // One line each, so that the information stays
                          // inside the panel.
                          _OneLine(
                            child: Row(
                              mainAxisSize: MainAxisSize.min,
                              spacing: 10,
                              children: facts,
                            ),
                          ),
                          _OneLine(child: information),
                        ],
                ),
              )
            : SingleChildScrollView(
                physics: const NeverScrollableScrollPhysics(),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    facts.first,
                    ?information,
                    Wrap(spacing: 10, children: facts.sublist(1)),
                  ],
                ),
              ),
      ),
    );
  }
}

/// Shows [child] on one line and shrinks it when the line is too short.
class _OneLine extends StatelessWidget {
  const _OneLine({required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => FittedBox(
    fit: BoxFit.scaleDown,
    alignment: Alignment.centerLeft,
    child: child,
  );
}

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
