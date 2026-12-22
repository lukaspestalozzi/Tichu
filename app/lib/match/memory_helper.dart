import 'package:material_ui/material_ui.dart' hide Card;
import 'package:tichu_engine/tichu_engine.dart';

import '../l10n/app_localizations.dart';
import 'card_face.dart';
import 'match_controller.dart';
import 'seat_panel.dart';
import 'styles.dart';
import 'texts.dart';

/// Opens the memory helper (E01-REQ-43): all 56 cards with the played ones
/// marked, and the finished tricks of the round. The player closes it and
/// is back at the table.
///
/// The helper shows what every player at a real table saw: the cards that
/// were played face up. It reads them from the view of the game session.
Future<void> showMemoryHelper(
  BuildContext context,
  MatchController controller,
) => showDialog<void>(
  context: context,
  builder: (context) => MemoryHelper(controller: controller),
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

/// The panel of the memory helper: the overview of all cards on the left,
/// the finished tricks of the round on the right.
class MemoryHelper extends StatelessWidget {
  const MemoryHelper({super.key, required this.controller});

  final MatchController controller;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    return MediaQuery.withClampedTextScaling(
      maxScaleFactor: 1.15,
      child: Dialog(
        key: const Key('tricks-panel'),
        // A phone in landscape is low: the panel uses most of the screen.
        insetPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
        child: ConstrainedBox(
          constraints: const BoxConstraints(maxWidth: 820, maxHeight: 440),
          child: Padding(
            padding: const EdgeInsets.fromLTRB(12, 4, 6, 8),
            // The panel follows the match while it is open.
            child: ListenableBuilder(
              listenable: controller,
              builder: (context, _) => Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  SizedBox(
                    height: 34,
                    child: Row(
                      children: [
                        Expanded(
                          child: Text(
                            l10n.tricksTitle,
                            style: strongText,
                            maxLines: 1,
                            overflow: TextOverflow.ellipsis,
                          ),
                        ),
                        TextButton(
                          key: const Key('tricks-close'),
                          onPressed: () => Navigator.of(context).pop(),
                          child: Text(l10n.tricksClose),
                        ),
                      ],
                    ),
                  ),
                  Expanded(
                    child: LayoutBuilder(
                      builder: (context, constraints) {
                        final overview = (constraints.maxWidth * 0.52).clamp(
                          270.0,
                          400.0,
                        );
                        return Row(
                          crossAxisAlignment: CrossAxisAlignment.start,
                          children: [
                            SizedBox(
                              width: overview,
                              child: SingleChildScrollView(
                                child: CardOverview(
                                  controller: controller,
                                  width: overview,
                                ),
                              ),
                            ),
                            const SizedBox(width: 12),
                            Expanded(child: _TrickList(controller: controller)),
                          ],
                        );
                      },
                    ),
                  ),
                ],
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// All 56 cards in a fixed order: one row for each suit from 2 to Ace, and
/// a row with the 4 special cards. A played card is struck through and
/// grey; a card in the hand of the player has a coloured frame; every
/// other card is plain.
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
            for (final card in _specialCards)
              cell(card, (width - _labelWidth) / _specialCards.length),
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

/// One mark of the overview with its meaning.
class _Legend extends StatelessWidget {
  const _Legend({required this.status, required this.text});

  final OverviewStatus status;
  final String text;

  @override
  Widget build(BuildContext context) => Row(
    mainAxisSize: MainAxisSize.min,
    children: [
      ExcludeSemantics(
        child: SizedBox(
          width: 20,
          height: 20,
          child: OverviewCard(card: const Card(0), status: status),
        ),
      ),
      const SizedBox(width: 4),
      Text(text, style: smallText),
    ],
  );
}

/// One card of the overview: its rank in the colour of its suit, or the
/// name of a special card, with the mark of its [status].
class OverviewCard extends StatelessWidget {
  const OverviewCard({super.key, required this.card, required this.status});

  final Card card;
  final OverviewStatus status;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final colors = Theme.of(context).colorScheme;
    final suit = card.suit;
    final name = cardName(l10n, card);
    final played = status == OverviewStatus.played;
    final own = status == OverviewStatus.own;
    final colour = played
        ? const Color(0xFF9E9E9E)
        : suit == null
        ? const Color(0xFF212121)
        : suitColor(suit);
    return Semantics(
      label: switch (status) {
        OverviewStatus.plain => name,
        OverviewStatus.played => l10n.overviewPlayedCard(name),
        OverviewStatus.own => l10n.overviewOwnCard(name),
      },
      excludeSemantics: true,
      child: DecoratedBox(
        decoration: BoxDecoration(
          color: played
              ? const Color(0xFFE0E0E0)
              : own
              ? colors.primaryContainer
              : const Color(0xFFFFFFFF),
          borderRadius: BorderRadius.circular(3),
          border: Border.all(
            color: own
                ? colors.primary
                : played
                ? const Color(0xFFBDBDBD)
                : const Color(0xFF757575),
            width: own ? 2 : 1,
          ),
        ),
        child: Padding(
          padding: const EdgeInsets.symmetric(horizontal: 1),
          child: FittedBox(
            fit: BoxFit.scaleDown,
            child: Text(
              suit == null ? name : rankText(l10n, card.rank),
              maxLines: 1,
              softWrap: false,
              style: TextStyle(
                fontSize: 12,
                height: 1.1,
                fontWeight: FontWeight.w700,
                color: colour,
                decoration: played ? TextDecoration.lineThrough : null,
                decorationColor: const Color(0xFF616161),
                decorationThickness: 2,
              ),
            ),
          ),
        ),
      ),
    );
  }
}

/// The finished tricks of the round, oldest first: each play with its seat
/// and its cards, and the seat that took the trick. The list starts at its
/// end, with the newest trick in sight.
class _TrickList extends StatefulWidget {
  const _TrickList({required this.controller});

  final MatchController controller;

  @override
  State<_TrickList> createState() => _TrickListState();
}

class _TrickListState extends State<_TrickList> {
  final ScrollController _scroll = ScrollController();

  /// The number of tricks that the list showed at its last jump to the end.
  int _shown = -1;

  /// Brings the newest trick into sight: when the helper opens, and when a
  /// trick ends while it is open.
  void _followTricks(int count) {
    if (count == _shown) return;
    _shown = count;
    WidgetsBinding.instance.addPostFrameCallback((_) {
      if (_scroll.hasClients) _scroll.jumpTo(_scroll.position.maxScrollExtent);
    });
  }

  @override
  void dispose() {
    _scroll.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final controller = widget.controller;
    final tricks = controller.view.tricks;
    _followTricks(tricks.length);
    if (tricks.isEmpty) {
      return Center(
        child: Text(
          l10n.tricksEmpty,
          key: const Key('tricks-empty'),
          style: smallText,
          textAlign: TextAlign.center,
        ),
      );
    }
    String seat(int seat) => seatText(l10n, controller.positionOf(seat));
    return LayoutBuilder(
      builder: (context, constraints) {
        final cardWidth = constraints.maxWidth >= 330 ? 26.0 : 22.0;
        return Scrollbar(
          controller: _scroll,
          thumbVisibility: true,
          child: SingleChildScrollView(
            key: const Key('tricks-list'),
            controller: _scroll,
            padding: const EdgeInsets.only(right: 10),
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                for (var i = 0; i < tricks.length; i++)
                  Padding(
                    key: Key('trick-row-${i + 1}'),
                    padding: const EdgeInsets.only(bottom: 6),
                    child: Column(
                      crossAxisAlignment: CrossAxisAlignment.start,
                      children: [
                        Wrap(
                          spacing: 8,
                          children: [
                            Text(l10n.trickNumber(i + 1), style: strongText),
                            Text(
                              l10n.trickTakenBy(seat(tricks[i].takenBy)),
                              key: Key('trick-row-${i + 1}-taken'),
                              style: smallText,
                            ),
                          ],
                        ),
                        const SizedBox(height: 2),
                        Wrap(
                          spacing: 10,
                          runSpacing: 3,
                          crossAxisAlignment: WrapCrossAlignment.center,
                          children: [
                            for (final (j, play) in tricks[i].plays.indexed)
                              Row(
                                key: Key('trick-row-${i + 1}-play-${j + 1}'),
                                mainAxisSize: MainAxisSize.min,
                                children: [
                                  Text(seat(play.seat), style: smallText),
                                  const SizedBox(width: 3),
                                  CardFan(
                                    cards: cardsInPlayOrder(play.combination),
                                    cardWidth: cardWidth,
                                    // The name of the seat keeps its room.
                                    maxWidth: constraints.maxWidth - 70,
                                  ),
                                ],
                              ),
                          ],
                        ),
                      ],
                    ),
                  ),
              ],
            ),
          ),
        );
      },
    );
  }
}
