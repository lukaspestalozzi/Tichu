import 'dart:math' as math;

import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'seat_panel.dart';
import 'sheet.dart';
import 'styles.dart';
import 'table_layout.dart';
import 'texts.dart';

/// Opens the memory helper (E01-REQ-43): all 56 cards with the played ones
/// marked, and one finished trick of the round. The player closes it and is
/// back at the table.
///
/// The helper shows what every player at a real table saw: the cards that
/// were played face up. It reads them from the view of the game session.
///
/// With the memory helper not [on] the sheet shows the last finished trick
/// only (E04-REQ-15).
Future<void> showMemoryHelper(
  BuildContext context,
  MatchController controller, {
  required bool on,
}) => showPaper<void>(
  context,
  (context) => MemoryHelper(controller: controller, on: on),
);

/// What the overview says about one card.
enum OverviewStatus {
  /// Nobody has shown the card in this round.
  plain,

  /// The card lies in a finished trick or in the open trick.
  played,

  /// The card is in the hand of the player.
  own,
}

/// The sheet of the memory helper: one finished trick of the round on the
/// left, "What is still out?" on the right (E05-REQ-39). With the memory
/// helper not [on]: the last finished trick alone, with no way to another one
/// (E04-REQ-15).
class MemoryHelper extends StatelessWidget {
  const MemoryHelper({super.key, required this.controller, required this.on});

  final MatchController controller;
  final bool on;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    if (!on) {
      return ShowSheet(
        key: const Key('tricks-panel'),
        closeKey: const Key('tricks-close'),
        maxWidth: 420,
        child: ListenableBuilder(
          listenable: controller,
          builder: (context, _) => SizedBox(
            height: 240,
            child: _TrickLook(controller: controller, lastOnly: true),
          ),
        ),
      );
    }
    return ShowSheet(
      key: const Key('tricks-panel'),
      closeKey: const Key('tricks-close'),
      maxWidth: 700,
      // The sheet follows the match while it is open.
      child: ListenableBuilder(
        listenable: controller,
        builder: (context, _) => LayoutBuilder(
          builder: (context, constraints) {
            final overview = (constraints.maxWidth * 0.55).clamp(270.0, 380.0);
            return SizedBox(
              height: 300,
              child: Row(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                spacing: 18,
                children: [
                  Expanded(child: _TrickLook(controller: controller)),
                  SizedBox(
                    width: overview,
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.stretch,
                      spacing: 6,
                      children: [
                        Padding(
                          padding: const EdgeInsets.only(
                            right: ShowSheet.cross,
                          ),
                          child: _Title(l10n.overviewTitle),
                        ),
                        Flexible(
                          child: SingleChildScrollView(
                            child: CardOverview(
                              controller: controller,
                              width: overview,
                            ),
                          ),
                        ),
                      ],
                    ),
                  ),
                ],
              ),
            );
          },
        ),
      ),
    );
  }
}

class _Title extends StatelessWidget {
  const _Title(this.text, {super.key});

  final String text;

  @override
  Widget build(BuildContext context) => FittedBox(
    fit: BoxFit.scaleDown,
    alignment: Alignment.centerLeft,
    child: Text(text, style: Theme.of(context).textTheme.titleLarge),
  );
}

/// All 56 cards in a fixed order: one row for each suit from 2 to Ace, and
/// a row with the 4 special cards. A played card is pale; a card in the
/// hand of the player lies on yellow; every other card is plain.
class CardOverview extends StatelessWidget {
  const CardOverview({
    super.key,
    required this.controller,
    required this.width,
  });

  final MatchController controller;
  final double width;

  static const double _labelWidth = 18;
  static const double _gap = 2;

  static const List<Card> _specialCards = [
    Card.mahJong,
    Card.dog,
    Card.phoenix,
    Card.dragon,
  ];

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final played = controller.playedCards;
    final own = controller.view.hand.toSet();
    OverviewStatus statusOf(Card card) => played.contains(card)
        ? OverviewStatus.played
        : own.contains(card)
        ? OverviewStatus.own
        : OverviewStatus.plain;

    final cellWidth = (width - _labelWidth) / 13;
    final cellHeight = (cellWidth * 1.2).clamp(22.0, 30.0);
    Widget cell(Card card, double cellWidth) => SizedBox(
      width: cellWidth,
      height: cellHeight + _gap,
      child: Padding(
        padding: const EdgeInsets.all(_gap / 2),
        child: OverviewCard(
          key: Key('overview-$card'),
          card: card,
          status: statusOf(card),
        ),
      ),
    );

    return Column(
      key: const Key('overview'),
      crossAxisAlignment: CrossAxisAlignment.start,
      mainAxisSize: MainAxisSize.min,
      children: [
        for (final suit in Suit.values)
          Row(
            children: [
              SizedBox(
                width: _labelWidth,
                child: Center(
                  child: Semantics(
                    label: suitText(l10n, suit),
                    child: CustomPaint(
                      size: const Size.square(12),
                      painter: SuitPainter(suit, suitColor(suit)),
                    ),
                  ),
                ),
              ),
              for (var rank = 2; rank <= Card.aceRank; rank++)
                cell(Card.suited(rank, suit), cellWidth),
            ],
          ),
        Row(
          children: [
            const SizedBox(width: _labelWidth),
            // "Mah Jong" is the longest name.
            for (final (index, card) in _specialCards.indexed)
              cell(card, (width - _labelWidth) * (index == 0 ? 0.31 : 0.23)),
          ],
        ),
        const SizedBox(height: 6),
        // What the 2 marks mean.
        Padding(
          padding: const EdgeInsets.only(left: _labelWidth),
          child: Wrap(
            spacing: 12,
            runSpacing: 2,
            crossAxisAlignment: WrapCrossAlignment.center,
            children: [
              _Legend(status: OverviewStatus.played, text: l10n.overviewPlayed),
              _Legend(status: OverviewStatus.own, text: l10n.overviewOwn),
            ],
          ),
        ),
      ],
    );
  }
}

/// One mark of the overview with its meaning, drawn in the mark.
class _Legend extends StatelessWidget {
  const _Legend({required this.status, required this.text});

  final OverviewStatus status;
  final String text;

  @override
  Widget build(BuildContext context) => DecoratedBox(
    decoration: _ground(status),
    child: Padding(
      padding: const EdgeInsets.symmetric(horizontal: 5, vertical: 2),
      child: Text(
        text,
        style: smallText.copyWith(
          color: status == OverviewStatus.played ? _pale(Look.ink) : Look.ink,
        ),
      ),
    ),
  );
}

BoxDecoration _ground(OverviewStatus status) => BoxDecoration(
  color: status == OverviewStatus.own ? Look.ownHand : null,
  borderRadius: const BorderRadius.all(Radius.circular(3)),
);

Color _pale(Color colour) =>
    Color.lerp(Look.paper, colour, colour == Look.ink ? 0.5 : 0.3)!;

/// One card of the overview: its rank in the colour of its suit, or the
/// name of a special card, with the mark of its [status].
class OverviewCard extends StatelessWidget {
  const OverviewCard({super.key, required this.card, required this.status});

  final Card card;
  final OverviewStatus status;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final suit = card.suit;
    final name = cardName(l10n, card);
    final colour = suit == null ? Look.ink : suitColor(suit);
    return Semantics(
      label: switch (status) {
        OverviewStatus.plain => name,
        OverviewStatus.played => l10n.overviewPlayedCard(name),
        OverviewStatus.own => l10n.overviewOwnCard(name),
      },
      excludeSemantics: true,
      child: DecoratedBox(
        decoration: _ground(status),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 1),
          child: FittedBox(
            fit: BoxFit.scaleDown,
            child: Text(
              suit == null ? name : rankText(l10n, card.rank),
              maxLines: 1,
              softWrap: false,
              style: TextStyle(
                fontFamily: suit == null ? Look.font : Look.brush,
                fontSize: suit == null ? 16 : 18,
                height: 1.1,
                color: status == OverviewStatus.played ? _pale(colour) : colour,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// One finished trick of the round: each play with its cards and its seat,
/// the oldest first, and who took the trick. It opens with the last
/// finished trick; the buttons go one trick back and forward. With [lastOnly]
/// it has no buttons and stays at the last finished trick, and it leaves room
/// for the cross of its sheet.
class _TrickLook extends StatefulWidget {
  const _TrickLook({required this.controller, this.lastOnly = false});

  final MatchController controller;
  final bool lastOnly;

  @override
  State<_TrickLook> createState() => _TrickLookState();
}

class _TrickLookState extends State<_TrickLook> {
  /// The index of the trick that the player went back to, or null for the
  /// last finished trick.
  int? _index;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final controller = widget.controller;
    final tricks = controller.view.tricks;
    if (tricks.isEmpty) {
      return Center(
        child: Text(
          l10n.tricksEmpty,
          key: const Key('tricks-empty'),
          style: sheetText,
          textAlign: TextAlign.center,
        ),
      );
    }
    final last = tricks.length - 1;
    final index = math.min(_index ?? last, last);
    final trick = tricks[index];
    final points = trick.cards.fold(0, (sum, card) => sum + card.points);

    Widget step(String key, String text, int to) => Flexible(
      child: SizedBox(
        height: TableLayout.buttonHeight,
        child: OutlinedButton(
          key: Key(key),
          onPressed: () => setState(() => _index = to == last ? null : to),
          child: FittedBox(fit: BoxFit.scaleDown, child: Text(text)),
        ),
      ),
    );

    return LayoutBuilder(
      builder: (context, constraints) {
        final cardWidth = constraints.maxWidth >= 260 ? 46.0 : 38.0;
        return Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          spacing: 6,
          children: [
            Padding(
              padding: EdgeInsets.only(
                right: widget.lastOnly ? ShowSheet.cross : 0,
              ),
              child: _Title(
                l10n.trickNumber(index + 1),
                key: const Key('look-title'),
              ),
            ),
            Expanded(
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                spacing: 6,
                children: [
                  Flexible(
                    child: SingleChildScrollView(
                      // Each trick starts at its first play.
                      key: ValueKey('look-$index'),
                      child: Wrap(
                        spacing: 8,
                        runSpacing: 4,
                        children: [
                          for (final (i, play) in trick.plays.indexed)
                            Column(
                              key: Key('look-play-${i + 1}'),
                              mainAxisSize: MainAxisSize.min,
                              children: [
                                CardFan(
                                  cards: cardsInPlayOrder(play.combination),
                                  cardWidth: cardWidth,
                                  maxWidth: constraints.maxWidth,
                                ),
                                Text(
                                  seatText(
                                    l10n,
                                    controller.positionOf(play.seat),
                                  ),
                                  style: smallText,
                                ),
                              ],
                            ),
                        ],
                      ),
                    ),
                  ),
                  Text(
                    l10n.lookedTrick(
                      trickText(l10n, trick, controller.positionOf),
                      l10n.trickPoints(points),
                    ),
                    key: const Key('look-taken'),
                    style: resultText,
                  ),
                ],
              ),
            ),
            // Each button has its own end: a tap after the first trick does
            // not go forward again.
            if (!widget.lastOnly)
              Row(
                mainAxisAlignment: MainAxisAlignment.spaceBetween,
                children: [
                  if (index > 0)
                    step(
                      'look-back',
                      '\u2039 ${l10n.trickNumber(index)}',
                      index - 1,
                    )
                  else
                    const SizedBox.shrink(),
                  if (index < last)
                    step(
                      'look-forward',
                      '${l10n.trickNumber(index + 2)} \u203a',
                      index + 1,
                    ),
                ],
              ),
          ],
        );
      },
    );
  }
}
