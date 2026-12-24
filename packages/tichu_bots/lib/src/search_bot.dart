import 'dart:math' as math;

import 'package:tichu_engine/tichu_engine.dart';

import 'bot.dart';
import 'heuristic_bot.dart';
import 'heuristic_params.dart';

/// A bot that looks ahead: level 2 of the bot ladder (E02-REQ-12).
///
/// For a request in the phase `playing` (and for the gift of a Dragon
/// trick) the bot
///
/// 1. lists a few candidate moves, the move of the heuristic bot first,
/// 2. deals the cards that it has not seen to the other seats, so that the
///    deal fits its seat view ([dealUnseenCards]),
/// 3. plays each candidate on that deal to the end of the round, with the
///    heuristic bot as the player of all 4 seats (a playout),
/// 4. repeats 2 and 3 for a number of deals and answers with the candidate
///    that has the best mean result. The result of a playout is the score
///    of the round for the team of the bot less the score of the other
///    team, calls included.
///
/// Before the first play of a round (Grand Tichu, the exchange and its call
/// request) and for "next round" the bot answers as the heuristic bot does.
///
/// The bot reads the seat view of its request and nothing else (INV-2,
/// AD-7): the cards of the other seats in a playout are its own random
/// deal. A playout moves a game state with `apply` of the engine only. All
/// random numbers come from the seed of the bot specification and the
/// content of the seat view, and no answer depends on what the bot was
/// asked before.
///
/// The number of deals has 2 modes:
///
/// - Search by count: the specification holds a playout count and no time
///   budget. The bot plays [playouts] deals and reads no clock. So two bots
///   with the same seed and playout count give the same answer to the same
///   request, whatever they were asked before (E02-REQ-13, AD-3). The
///   simulation uses this mode.
/// - Search by time: every other specification. The bot deals until its
///   time budget is nearly used, or until its deal limit (E02-REQ-15,
///   E02-REQ-21): the playout count of the specification, and [maxDeals]
///   with no count. The budget is the shorter one of the budget of the
///   request and the budget of the specification, and a quarter of it for
///   a request with no need to act: the table asks for a bomb out of turn
///   before it asks the seat on turn. This mode is not
///   repeatable: the number of deals, and with it the answer, depends on
///   the speed of the machine. The phone uses this mode.
///
/// The bot keeps one number between two requests: the fewest deals of its
/// searches, for the bot report ([fewestDeals]). No decision reads it.
final class SearchBot implements Bot, DealCounter {
  /// The bot of [spec]. [startClock] is the clock of the search by time: a
  /// test passes its own one. [playerParams] are the numbers of the rules
  /// of the heuristic bot that plays the playouts: the default values with
  /// none. [player] plays the playouts in place of the heuristic bot.
  ///
  /// Throws an [ArgumentError] when the playout count of [spec] is below 1,
  /// and when its time budget is below 1 ms or no whole number of
  /// milliseconds.
  SearchBot(
    this.spec, {
    this._startClock = _startStopwatch,
    HeuristicParams playerParams = const HeuristicParams(),
    RoundPlayer? player,
  }) : playouts = spec.playouts,
       _player =
           player ??
           HeuristicBot(
             BotSpec(
               botId: HeuristicBot.id,
               level: HeuristicBot.level,
               seed: spec.seed,
             ),
             params: playerParams,
           ) {
    final playouts = this.playouts;
    if (playouts != null && playouts < 1) {
      throw ArgumentError.value(playouts, 'spec.playouts', 'below 1');
    }
    final budget = spec.budget;
    if (budget != null && !BotSpec.isWholeBudget(budget)) {
      throw ArgumentError.value(
        budget,
        'spec.budget',
        'must be a whole number of milliseconds from 1 ms to 1 hour',
      );
    }
  }

  /// The bot id of this bot in a [BotSpec].
  static const String id = 'search';

  /// The place of this bot on the ladder of bot levels.
  static const int level = 2;

  /// The playout count that the simulation runner gives a search bot with
  /// no count of its own (`--team-a search`). The bot itself does not read
  /// the value: a specification with no count means "search by time".
  static const int defaultPlayouts = 80;

  /// The most deals of a search by time whose specification holds no
  /// playout count. With this many deals the bot answers, also when time
  /// is left: a move late in a round does not use up the whole budget.
  static const int maxDeals = 200;

  @override
  final BotSpec spec;

  /// The playout count of the specification, see [BotSpec.playouts]: the
  /// number of deals of a search by count, and the deal limit of a search
  /// by time. Null for a search by time with the limit [maxDeals].
  final int? playouts;

  /// Starts the clock of one search by time.
  final SearchClock _startClock;

  @override
  int? get fewestDeals => _fewestDeals;
  int? _fewestDeals;

  /// The player of every seat in a playout, and of the requests before the
  /// first play of a round.
  final RoundPlayer _player;

  // Scratch lists of [_holdsBomb].
  final List<int> _perRank = List<int>.filled(13, 0);
  final List<int> _perSuit = List<int>.filled(Suit.values.length, 0);

  @override
  Future<Move?> chooseMove(BotRequest request) async => choose(request);

  /// The answer of [chooseMove] with no future.
  Move? choose(BotRequest request) {
    final report = search(request);
    if (report != null) return report.best;
    return _withoutSearch(request);
  }

  /// Plays out the candidate moves of [request] and reports the result of
  /// each one. Null when the bot answers [request] with no playout, as the
  /// heuristic bot does: before the first play of a round, for "next
  /// round", with one legal move (a Tichu call that the heuristic bot does
  /// not make is not counted), and when the seat need not act and has no
  /// bomb for the trick of an opponent.
  ///
  /// A search by count plays [playouts] deals. A search by time plays at
  /// least one deal. It plays one more while fewer deals than its limit
  /// are played and the time used plus the time of the longest deal so far
  /// is at most 9/10 of the budget: the next deal then most likely ends
  /// within the budget, and one tenth stays for the way of the answer to
  /// the table. The bot starts the clock before it lists the candidates,
  /// so that work is part of the time used, and reads it one time after
  /// each deal.
  SearchReport? search(BotRequest request) {
    final playouts = this.playouts;
    final byCount = playouts != null && spec.budget == null;
    final elapsed = byCount ? null : _startClock();
    final view = request.view;
    final candidates = candidatesOf(request);
    if (candidates == null) return null;

    final seat = view.seat;
    final count = candidates.length;
    final sums = List<double>.filled(count, 0);
    final requestSeed = requestSeedOf(spec.seed, request);
    void playDeal(int deal) {
      // The same deal for every candidate: the luck of the deal cancels
      // out when two candidates are compared.
      final hands = dealUnseenCards(view, Rng.forRound(requestSeed, deal));
      final root = rootOf(view, hands);
      for (var i = 0; i < count; i++) {
        sums[i] += playOut(root, seat, candidates[i]);
      }
    }

    var deals = 0;
    if (byCount) {
      // By count: no clock.
      for (; deals < playouts; deals++) {
        playDeal(deals);
      }
    } else {
      final own = spec.budget;
      var budget = own != null && own < request.budget ? own : request.budget;
      // The table asks for an optional move before it asks the seat on
      // turn, so this search makes the next move wait.
      if (!request.mustAct) budget ~/= _optionalShare;
      final limit = budget * 9 ~/ 10;
      final mostDeals = playouts ?? maxDeals;
      var used = Duration.zero;
      var longest = Duration.zero;
      do {
        playDeal(deals++);
        final now = elapsed!();
        if (now - used > longest) longest = now - used;
        used = now;
      } while (deals < mostDeals && used + longest <= limit);
    }
    final fewest = _fewestDeals;
    if (fewest == null || deals < fewest) _fewestDeals = deals;
    final means = [for (final sum in sums) sum / deals];

    // The best mean; of equal means the first one, so the move of the
    // heuristic bot stays when no other move is better.
    var best = 0;
    for (var i = 1; i < count; i++) {
      if (means[i] > means[best]) best = i;
    }
    return SearchReport._(
      candidates: List<Move?>.unmodifiable(candidates),
      means: List<double>.unmodifiable(means),
      deals: deals,
      best: candidates[best],
    );
  }

  /// The answer to a request with no search: the answer of the heuristic
  /// bot.
  ///
  /// - Before the first play of a round and for "next round".
  /// - The seat need not act and has no bomb for the trick of an opponent:
  ///   a Tichu call or no move.
  /// - The seat must act and has one legal move besides a Tichu call that
  ///   the heuristic bot does not make: that move.
  Move? _withoutSearch(BotRequest request) => _player.choose(request);

  // -------------------------------------------------------------------------
  // Candidates

  /// The candidate moves of [request], the answer of the heuristic bot
  /// first. Null stands for "no move" in a request that needs none. Returns
  /// null when the bot answers with no search, see [_withoutSearch].
  ///
  /// With [calls] false no candidate is a Tichu call, and the first
  /// candidate is the move of the heuristic bot without a call: the
  /// [ExpertBot] decides its calls in a search of their own.
  List<Move?>? candidatesOf(BotRequest request, {bool calls = true}) {
    final view = request.view;
    final seat = view.seat;
    if (view.phase == Phase.dragonGift) {
      if (view.turn != seat) return null;
      final first = _player.choose(request)!;
      return [
        first,
        for (final move in legalMovesInView(view))
          if (move is GiveDragonTrick && move != first) move,
      ];
    }
    if (view.phase != Phase.playing || view.hand.isEmpty) return null;

    if (view.turn != seat) {
      // A bomb out of turn, on the trick of an opponent.
      if (view.trick.isEmpty ||
          teamOf(view.trick.last.seat) == teamOf(seat) ||
          !_holdsBomb(view.hand)) {
        return null;
      }
      final bombs = _representatives(view, legalMovesInView(view));
      if (bombs.isEmpty) return null;
      final heuristic = _player.choose(request, mayCall: calls);
      // The call of the heuristic bot comes before a bomb: the seat can
      // call only while it holds 14 cards.
      if (heuristic is CallTichu) return null;
      return [
        if (heuristic is PlayCards) heuristic,
        null,
        if (bombs.first.move != heuristic) bombs.first.move,
      ];
    }

    final legal = legalMovesInView(view);
    if (legal.length < 2) return null;
    final heuristic = _player.choose(request, mayCall: calls);
    if (heuristic is CallTichu) {
      // The heuristic bot wants to call Tichu: the search compares the call
      // with the play of the heuristic bot and no call. After a call the
      // table asks again, and the bot then looks for its play.
      return [
        heuristic,
        _player.choose(
          BotRequest(
            view: withCall(view),
            mustAct: true,
            budget: request.budget,
          ),
        ),
      ];
    }
    // A Tichu call that the heuristic bot does not make is no candidate.
    // With one other legal move the seat has no choice.
    if (legal.length == 2 && legal.first is CallTichu) return null;
    final candidates = <Move?>[];
    void add(Move? move) {
      if (candidates.length < _maxCandidates && !candidates.contains(move)) {
        candidates.add(move);
      }
    }

    add(heuristic);
    if (view.trick.isNotEmpty) {
      if (legal.contains(const Pass())) add(const Pass());
      final plays = _representatives(view, legal);
      // The lowest plays, the highest plays and the lowest bomb.
      final others = [
        for (final play in plays)
          if (!play.combination.isBomb) play,
      ];
      for (var i = 0; i < others.length && i < _lowAnswers; i++) {
        add(others[i].move);
      }
      for (
        var i = others.length - 1;
        i >= 0 && i >= others.length - _highAnswers;
        i--
      ) {
        add(others[i].move);
      }
      for (final play in plays) {
        if (play.combination.isBomb) {
          add(play.move);
          break;
        }
      }
    } else {
      // A lead: of each type the lowest plays and the highest one. Of the
      // straights and the pair sequences only the longest ones: a hand with
      // a long straight has a straight of every shorter length too.
      final groups = <CombinationType, List<_Play>>{};
      for (final play in _representatives(view, legal)) {
        final combination = play.combination;
        final group = groups[combination.type] ??= [];
        if (group.isNotEmpty &&
            group.first.combination.length != combination.length) {
          // The plays come ordered by length: this one is longer.
          group.clear();
        }
        group.add(play);
      }
      for (final group in groups.values) {
        for (var i = 0; i < group.length && i < _lowLeads; i++) {
          add(group[i].move);
        }
        if (group.length > _lowLeads) add(group.last.move);
      }
    }
    if (candidates.length < 2) {
      // Plays that differ in their suits only: the search still compares 2
      // moves.
      for (final move in legal) {
        if (move is CallTichu) continue;
        add(move);
        if (candidates.length == 2) break;
      }
    }
    return candidates;
  }

  /// The plays of [_representatives] as moves, for a bot that looks at
  /// every play of the hand and not only at the candidates of the search.
  List<PlayCards> representativeMoves(SeatView view, List<Move> legal) => [
    for (final play in _representatives(view, legal)) play.move,
  ];

  /// One play for each combination that [legal] holds, by type and by the
  /// ranks of its cards: the plays of a group differ in their suits only.
  /// Ordered from the lowest play to the highest; of 2 plays with the same
  /// rank (2 full houses with the same triple, 2 places of the Phoenix) the
  /// one with the lower cards comes first. A play that holds the Mah Jong comes
  /// with the wish of [_wishOf].
  List<_Play> _representatives(SeatView view, List<Move> legal) {
    final bombCards = _bombCardsOf(view.hand);
    final byKey = <String, _Play>{};
    for (final move in legal) {
      // The lower reading of the Phoenix and the wishes: one form of each
      // play only.
      if (move is! PlayCards || move.wish != null || move.phoenixAs != null) {
        continue;
      }
      final combination = classify(move.cards);
      if (combination == null) continue;
      final withPhoenix =
          combination.length > 1 && move.cards.contains(Card.phoenix);
      final order = combination.length == 1
          ? move.cards[0].strength * 2
          : combination.rank2;
      // The type and the ranks of the cards, the special cards included.
      final strengths = [for (final card in move.cards) card.strength]..sort();
      final key = '${combination.type.index}:${strengths.join(',')}';
      // The play that takes the fewest cards out of a bomb.
      var broken = 0;
      if (bombCards != null && !combination.isBomb) {
        for (final card in move.cards) {
          if (bombCards.contains(card)) broken++;
        }
      }
      final known = byKey[key];
      if (known == null || broken < known.broken) {
        byKey[key] = _Play(
          move,
          combination,
          order * 2 + (withPhoenix ? 1 : 0),
          broken,
        );
      }
    }
    final wish = _wishOf(view);
    final plays = [
      for (final play in byKey.values)
        wish != null && play.move.cards.contains(Card.mahJong)
            ? _Play(
                PlayCards(play.move.cards, wish: wish),
                play.combination,
                play.order,
                play.broken,
              )
            : play,
    ];
    return plays..sort((a, b) {
      if (a.combination.isBomb != b.combination.isBomb) {
        return a.combination.isBomb ? 1 : -1;
      }
      if (a.combination.isBomb) {
        return beats(a.combination, b.combination) ? 1 : -1;
      }
      final byType = a.combination.type.index - b.combination.type.index;
      if (byType != 0) return byType;
      final byLength = a.combination.length - b.combination.length;
      if (byLength != 0) return byLength;
      if (a.order != b.order) return a.order - b.order;
      return _strengthSum(a.move.cards) - _strengthSum(b.move.cards);
    });
  }

  static int _strengthSum(List<Card> cards) {
    var sum = 0;
    for (final card in cards) {
      sum += card.strength;
    }
    return sum;
  }

  /// The cards of [hand] that are part of a bomb, or null with no bomb.
  Set<Card>? _bombCardsOf(List<Card> hand) {
    if (!_holdsBomb(hand)) return null;
    Set<Card>? cards;
    for (final combination in combinationsIn(hand)) {
      if (combination.isBomb) (cards ??= {}).addAll(combination.cards);
    }
    return cards;
  }

  /// True when [hand] holds a bomb: a rank 4 times, or 5 cards of one suit
  /// in a row. The heuristic bot has no bomb to play with any other hand,
  /// so a playout need not ask it.
  bool _holdsBomb(List<Card> hand) {
    if (hand.length < 4) return false;
    final perRank = _perRank..fillRange(0, 13, 0);
    // The ranks of each suit as bits.
    final perSuit = _perSuit..fillRange(0, 4, 0);
    for (final card in hand) {
      if (!card.isSuited) continue;
      final rank = card.id >> 2;
      if (++perRank[rank] == 4) return true;
      perSuit[card.id & 3] |= 1 << rank;
    }
    for (final ranks in perSuit) {
      if (ranks & (ranks >> 1) & (ranks >> 2) & (ranks >> 3) & (ranks >> 4) !=
          0) {
        return true;
      }
    }
    return false;
  }

  /// The wish that comes with the Mah Jong, as the heuristic bot wishes:
  /// the highest rank that the hand does not hold, or the lowest one while
  /// the call of the partner is open.
  static int? _wishOf(SeatView view) {
    if (!view.hand.contains(Card.mahJong)) return null;
    final held = List<bool>.filled(15, false);
    for (final card in view.hand) {
      if (card.isSuited) held[card.rank] = true;
    }
    final partnerCalled =
        view.calls[partnerOf(view.seat)] != TichuCall.none &&
        view.finishOrder.isEmpty;
    if (partnerCalled) {
      for (var rank = 2; rank <= Card.aceRank; rank++) {
        if (!held[rank]) return rank;
      }
    } else {
      for (var rank = Card.aceRank; rank >= 2; rank--) {
        if (!held[rank]) return rank;
      }
    }
    return null;
  }

  /// [view] after a Tichu call of its seat.
  static SeatView withCall(SeatView view) => SeatView(
    seat: view.seat,
    targetPoints: view.targetPoints,
    roundIndex: view.roundIndex,
    totals: view.totals,
    rounds: view.rounds,
    phase: view.phase,
    hand: view.hand,
    cardCounts: view.cardCounts,
    grandTichuDecided: view.grandTichuDecided,
    calls: List<TichuCall>.unmodifiable([
      for (var seat = 0; seat < seatCount; seat++)
        seat == view.seat ? TichuCall.tichu : view.calls[seat],
    ]),
    exchanged: view.exchanged,
    given: view.given,
    received: view.received,
    turn: view.turn,
    seatsToAct: view.seatsToAct,
    trick: view.trick,
    passes: view.passes,
    won: view.won,
    tricks: view.tricks,
    wish: view.wish,
    finishOrder: view.finishOrder,
    result: view.result,
    readyForNextRound: view.readyForNextRound,
  );

  // -------------------------------------------------------------------------
  // Playouts

  /// A game state that fits [view], with the cards [hands] in the hands of
  /// the 4 seats. The seed of the match and the exchange cards of the other
  /// seats are not in a seat view. A playout ends with the score of the
  /// round and reads neither.
  static GameState _stateOf(SeatView view, List<List<Card>> hands) => GameState(
    setup: MatchSetup(seed: 0, targetPoints: view.targetPoints),
    roundIndex: view.roundIndex,
    totals: view.totals,
    rounds: view.rounds,
    phase: view.phase,
    hands: hands,
    grandTichuDecided: view.grandTichuDecided,
    calls: view.calls,
    turn: view.turn,
    trick: view.trick,
    passes: view.passes,
    won: view.won,
    tricks: view.tricks,
    wish: view.wish,
    finishOrder: view.finishOrder,
    result: view.result,
    readyForNextRound: view.readyForNextRound,
  );

  /// The game state from which every candidate of a request with [view] is
  /// played out on the deal [hands]. Public for the tests.
  ///
  /// The table asks every seat for a Tichu call before the next move. So
  /// the other seats that still hold 14 cards call here, with the hands of
  /// the deal, before a candidate is played: every candidate of the request
  /// meets the same calls. A call after the candidate would depend on how
  /// many cards the candidate plays.
  GameState rootOf(SeatView view, List<List<Card>> hands) {
    var state = _stateOf(view, hands);
    if (state.phase != Phase.playing) return state;
    for (var other = 0; other < seatCount; other++) {
      if (other == view.seat ||
          hands[other].length != 14 ||
          state.calls[other] != TichuCall.none) {
        continue;
      }
      final move = _player.choose(
        BotRequest(
          view: viewFor(state, other),
          mustAct: false,
          budget: Duration.zero,
        ),
      );
      if (move is CallTichu) state = _apply(state, other, move);
    }
    return state;
  }

  /// Plays [first] of [seat] on [root] and then the round to its end, with
  /// the heuristic bot in every seat. Null for [first] means that the seat
  /// makes no move now. Returns the score of the round for the team of
  /// [seat] less the score of the other team. Public for the tests.
  double playOut(GameState root, int seat, Move? first) {
    var state = root;
    // The seat that is not asked for a bomb in the next step.
    var silent = -1;
    if (first == null) {
      silent = seat;
    } else {
      state = _apply(state, seat, first);
    }
    var steps = 0;
    while (state.phase == Phase.playing || state.phase == Phase.dragonGift) {
      if (++steps > 2000) throw StateError('a playout does not end');
      final turn = state.turn!;
      var actor = turn;
      Move? move;
      if (state.phase == Phase.playing && state.trick.isNotEmpty) {
        // A bomb out of turn, in the order in which the table asks. The
        // seats call Tichu at their turn.
        for (var other = 0; other < seatCount; other++) {
          if (other == turn || other == silent) continue;
          if (!_holdsBomb(state.hands[other])) continue;
          move = _player.choose(
            BotRequest(
              view: viewFor(state, other),
              mustAct: false,
              budget: Duration.zero,
            ),
          );
          if (move != null) {
            actor = other;
            break;
          }
        }
      }
      silent = -1;
      move ??= _player.choose(
        BotRequest(
          view: viewFor(state, turn),
          mustAct: true,
          budget: Duration.zero,
        ),
      );
      state = _apply(state, actor, move!);
    }
    final score = state.result!.score;
    final team = teamOf(seat);
    return (score[team] - score[1 - team]).toDouble();
  }

  static GameState _apply(GameState state, int seat, Move move) {
    final result = apply(state, seat, move);
    if (result is Accepted) return result.state;
    throw StateError('playout: seat $seat, $move: $result');
  }
}

/// Starts the clock of one search by time and returns the function that
/// gives the time used since then. A [SearchBot] with no playout count
/// calls it one time for each call of [SearchBot.search], and a bot with a
/// count never calls it.
typedef SearchClock = Duration Function() Function();

/// The clock of a search by time outside the tests: a new [Stopwatch].
Duration Function() _startStopwatch() {
  final watch = Stopwatch()..start();
  return () => watch.elapsed;
}

/// A search by time for a request with no need to act (a bomb out of turn)
/// gets this part of the budget: one quarter.
const int _optionalShare = 4;

/// How many of the lowest and of the highest plays on an open trick are
/// candidates.
const int _lowAnswers = 3;
const int _highAnswers = 2;

/// How many of the lowest leads of each type are candidates. The highest
/// lead of each type is one more candidate.
const int _lowLeads = 2;

/// The most candidates of one request. With the playout count it bounds
/// the work of a request: at most this many playouts for each deal. It also
/// bounds the time of one deal in a search by time.
const int _maxCandidates = 16;

/// One play of the hand with its combination.
final class _Play {
  const _Play(this.move, this.combination, this.order, this.broken);

  final PlayCards move;
  final Combination combination;

  /// The place of the play among the plays of its type and length.
  final int order;

  /// How many of its cards the play takes out of a bomb.
  final int broken;
}

/// What a search of the [SearchBot] found for one request.
final class SearchReport {
  const SearchReport._({
    required this.candidates,
    required this.means,
    required this.deals,
    required this.best,
  });

  /// The moves that the bot played out, the answer of the heuristic bot
  /// first. Null stands for "no move" in a request that needs none.
  final List<Move?> candidates;

  /// The mean result of the playouts of each candidate: the score of the
  /// round for the team of the bot less the score of the other team.
  final List<double> means;

  /// The number of deals. Each candidate was played out one time on each
  /// deal.
  final int deals;

  /// The answer of the bot: one of [candidates].
  final Move? best;
}

/// Deals the cards that the seat of [view] has not seen to the other seats,
/// with the random numbers of [rng]. Returns the hand of each seat, ordered
/// by card id.
///
/// The deal fits the view:
///
/// - The seat of the view holds the hand of the view.
/// - Every other seat holds as many cards as the view counts for it.
/// - No hand holds a card of the open trick or of a finished trick.
/// - A card that the seat gave in the exchange and that was not played is
///   in the hand of the seat that got it.
/// - The Mah Jong, while it is not played, is in the hand of the seat that
///   led the first trick of the round.
///
/// All other cards go to the seats at random. Throws a [StateError] when
/// the view shows fewer unseen cards than the other seats hold.
List<List<Card>> dealUnseenCards(SeatView view, Rng rng) {
  final seat = view.seat;
  final counts = view.cardCounts;
  final seen = List<bool>.filled(Card.count, false);
  for (final card in view.hand) {
    seen[card.id] = true;
  }
  for (final trick in view.tricks) {
    for (final play in trick.plays) {
      for (final card in play.combination.cards) {
        seen[card.id] = true;
      }
    }
  }
  for (final play in view.trick) {
    for (final card in play.combination.cards) {
      seen[card.id] = true;
    }
  }
  final hands = [
    for (var other = 0; other < seatCount; other++)
      other == seat ? view.hand : <Card>[],
  ];
  // Puts a card whose holder the view tells into the hand of that seat.
  void place(Card card, int holder) {
    if (holder == seat || seen[card.id]) return;
    if (hands[holder].length >= counts[holder]) return;
    hands[holder].add(card);
    seen[card.id] = true;
  }

  final given = view.given;
  if (given != null) {
    for (var i = 0; i < given.length; i++) {
      place(given[i], (seat + 1 + i) % seatCount);
    }
  }
  final firstLeader = view.tricks.isNotEmpty
      ? view.tricks.first.plays.first.seat
      : view.trick.isNotEmpty
      ? view.trick.first.seat
      : (view.phase == Phase.playing ? view.turn : null);
  if (firstLeader != null) place(Card.mahJong, firstLeader);

  final pool = [
    for (var id = 0; id < Card.count; id++)
      if (!seen[id]) Card(id),
  ];
  rng.shuffle(pool);
  var next = 0;
  for (var other = 0; other < seatCount; other++) {
    if (other == seat) continue;
    final hand = hands[other];
    final missing = counts[other] - hand.length;
    if (next + missing > pool.length) {
      throw StateError(
        'the view of seat $seat shows fewer unseen cards than the other '
        'seats hold',
      );
    }
    for (var i = 0; i < missing; i++) {
      hand.add(pool[next++]);
    }
    hand.sort();
  }
  return hands;
}

/// Deals the unseen cards as [dealUnseenCards] does, so that the hand of a
/// seat that has called Tichu or Grand Tichu is one with which seats call.
///
/// The first 14 cards of a seat that has called are the cards of its hand
/// in the deal and the cards that it has played. [judge] names the cost of
/// such a hand, see [HeuristicBot.costOfFreshHand], and the chance of a
/// call falls with the cost as [callChanceOf] says. The function deals up
/// to [tries] times and takes each deal with the chance that all seats
/// that have called would call with it. With none taken, the answer is
/// the deal with the highest such chance.
///
/// With [quiet] the deal also fits the seats that made no call: a seat
/// that has played a card and has not called, and whose partner has not
/// called, holds its hand with the chance of no call.
///
/// With no seat to fit the answer is the one of [dealUnseenCards] with the
/// same [rng].
List<List<Card>> dealFittingCalls(
  SeatView view,
  Rng rng,
  HeuristicBot judge, {
  bool quiet = false,
  int tries = 16,
}) {
  final seat = view.seat;
  final callers = [
    for (var other = 0; other < seatCount; other++)
      if (other != seat &&
          view.calls[other] != TichuCall.none &&
          view.cardCounts[other] > 0)
        other,
  ];
  final silent = [
    if (quiet)
      for (var other = 0; other < seatCount; other++)
        if (other != seat &&
            view.calls[other] == TichuCall.none &&
            view.calls[partnerOf(other)] == TichuCall.none &&
            view.cardCounts[other] > 0 &&
            view.cardCounts[other] < 14)
          other,
  ];
  if (callers.isEmpty && silent.isEmpty) return dealUnseenCards(view, rng);
  final played = [for (var other = 0; other < seatCount; other++) <Card>[]];
  for (final trick in view.tricks) {
    for (final play in trick.plays) {
      played[play.seat].addAll(play.combination.cards);
    }
  }
  for (final play in view.trick) {
    played[play.seat].addAll(play.combination.cards);
  }
  List<List<Card>>? best;
  var bestChance = -1.0;
  for (var i = 0; i < tries; i++) {
    final hands = dealUnseenCards(view, rng);
    var chance = 1.0;
    for (final caller in callers) {
      chance *= callChanceOf(
        judge.costOfFreshHand([...hands[caller], ...played[caller]]..sort()),
      );
    }
    for (final other in silent) {
      chance *=
          1 -
          callChanceOf(
            judge.costOfFreshHand([...hands[other], ...played[other]]..sort()),
          );
    }
    if (rng.nextInt(1 << 20) < chance * (1 << 20)) return hands;
    if (chance > bestChance) {
      bestChance = chance;
      best = hands;
    }
  }
  return best!;
}

/// The chance that a seat calls Tichu or Grand Tichu with a hand of the
/// [cost] of [HeuristicBot.costOfFreshHand] with the tuned numbers of the
/// rules. The curve fits the calls of the network bot in 12,000 rounds:
/// 87 % of the hands with a cost under -3, half of the hands with the cost
/// 0.5, 9 % with the cost 4.5.
double callChanceOf(double cost) => 1 / (1 + math.exp((cost - 0.5) / 1.7));

/// The seed of the random numbers of one request: a mix of [seed] and of
/// what [request] shows. The mix uses 32-bit integer operations only, so it
/// is the same in every run and on every platform (`Object.hash` gives no
/// such promise).
int requestSeedOf(int seed, BotRequest request) {
  final view = request.view;
  var hash = 0x811C9DC5;
  void mix(int value) {
    hash = _mul32(hash ^ (value & 0xFFFFFFFF), 0x01000193);
    hash ^= hash >> 15;
  }

  void mixPlay(TrickPlay play) {
    mix(100 + play.seat);
    for (final card in play.combination.cards) {
      mix(card.id);
    }
  }

  mix(seed);
  mix(seed ~/ 0x100000000);
  mix(view.seat);
  mix(request.mustAct ? 1 : 0);
  mix(view.roundIndex);
  mix(view.phase.index);
  mix(view.turn ?? -1);
  mix(view.wish ?? 0);
  view.totals.forEach(mix);
  view.cardCounts.forEach(mix);
  for (final call in view.calls) {
    mix(call.index);
  }
  for (final card in view.hand) {
    mix(card.id);
  }
  for (final trick in view.tricks) {
    mix(200 + trick.takenBy);
    trick.plays.forEach(mixPlay);
  }
  mix(300);
  view.trick.forEach(mixPlay);
  mix(400);
  view.passes.forEach(mix);
  return hash;
}

/// The low 32 bits of [a] * [b]. No step exceeds 2^53.
int _mul32(int a, int b) {
  final low = (a & 0xFFFF) * b;
  final high = ((a >> 16) * b) & 0xFFFF;
  return (low + high * 0x10000) & 0xFFFFFFFF;
}
