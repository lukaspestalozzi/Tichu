import 'package:tichu_engine/tichu_engine.dart';

import 'bot.dart';
import 'heuristic_bot.dart';
import 'heuristic_params.dart';
import 'neural/neural_bot.dart';
import 'neural/trained_net.dart';
import 'search_bot.dart';

/// Which parts of the [ExpertBot] are switched on. The duel tool switches
/// parts on and off to measure each of them. The bot of the app is the one
/// of [ExpertBot.trained].
final class ExpertOptions {
  const ExpertOptions({
    this.halving = true,
    this.searchCalls = false,
    this.searchEarlyCalls = true,
    this.searchGrandTichu = true,
    this.callMargin = 0,
    this.dealsFitCalls = false,
  });

  /// Reads the letters of [text]: `h` halving, `c` the Tichu call at the
  /// first play, `e` the Tichu call before the exchange, `g` Grand Tichu,
  /// `a` deals that fit the calls of the other seats.
  /// A number behind `m` is the call margin. `-` alone switches all off.
  factory ExpertOptions.parse(String text) {
    final margin = RegExp(r'm(-?[0-9]+)').firstMatch(text);
    final letters = text.replaceAll(RegExp(r'm-?[0-9]+'), '');
    if (!RegExp(r'^(-|[hcega]+)$').hasMatch(letters)) {
      throw FormatException('"$text" are no options of the expert bot');
    }
    return ExpertOptions(
      halving: letters.contains('h'),
      searchCalls: letters.contains('c'),
      searchEarlyCalls: letters.contains('e'),
      searchGrandTichu: letters.contains('g'),
      callMargin: margin == null ? 0 : double.parse(margin.group(1)!),
      dealsFitCalls: letters.contains('a'),
    );
  }

  /// The search drops the worse half of the candidate moves several times
  /// and plays the next deals with the other half only. Off: every
  /// candidate is played on every deal, as the [SearchBot] does.
  final bool halving;

  /// The bot decides the Tichu call before its first play with playouts.
  final bool searchCalls;

  /// The bot decides the Tichu call before the exchange with playouts.
  final bool searchEarlyCalls;

  /// The bot decides Grand Tichu with playouts.
  final bool searchGrandTichu;

  /// A call must be this many points better than no call.
  final double callMargin;

  /// In the deals of the play a seat that has called holds a hand with
  /// which seats call, see [dealFittingCalls]. Off: its cards are random.
  final bool dealsFitCalls;
}

/// The strongest bot: level 4 of the bot ladder, see [ExpertBot.trained].
///
/// It searches as the [SearchBot] does, with playouts on deals of the unseen
/// cards, and differs in these parts:
///
/// - Halving: the candidates share the playouts of a request unequally.
///   After each of a few stages the worse half of the candidates is out,
///   so most playouts compare the best moves. A request costs as many
///   playouts as one of the search bot with the same count.
/// - Calls: Grand Tichu, the Tichu call before the exchange and the Tichu
///   call before the first play are decided with playouts of the whole
///   round, one arm with the call and one without, or by the [caller].
/// - The move network: a network bot can be the player of the playouts in
///   place of the heuristic bot, the [caller] and the [adviser] of the
///   search.
///
/// The bot reads the seat view of its request and nothing else (INV-2,
/// AD-7). The 2 modes of the search bot hold here too: a specification
/// with a playout count and no budget reads no clock and repeats.
final class ExpertBot implements Bot, DealCounter {
  ExpertBot(
    this.spec, {
    this.options = const ExpertOptions(),
    this.playerParams = const HeuristicParams(),
    RoundPlayer? player,
    this.caller,
    this.adviser,
    this.adviserDeals = 0,
    this._startClock = _startStopwatch,
  }) : _search = SearchBot(
         BotSpec(
           botId: SearchBot.id,
           level: SearchBot.level,
           seed: spec.seed,
           playouts: spec.playouts,
           budget: spec.budget,
         ),
         playerParams: playerParams,
         player: player,
       ),
       _player =
           player ??
           HeuristicBot(
             BotSpec(
               botId: HeuristicBot.id,
               level: HeuristicBot.level,
               seed: spec.seed,
             ),
             params: playerParams,
           );

  /// The expert bot of the bot ladder, built from [spec] alone (AD-7): the
  /// bot that `createBot` builds.
  ///
  /// The move network of the package ([trainedNet]) is the caller, the
  /// adviser and the player of the playouts, the numbers of the rules are
  /// the tuned ones, and the deals fit the calls. The values of the adviser
  /// weigh as many deals as the deal limit of [spec].
  factory ExpertBot.trained(BotSpec spec) {
    final network = NeuralBot(
      spec,
      trainedNet,
      playerParams: HeuristicParams.tuned,
    );
    return ExpertBot(
      spec,
      options: const ExpertOptions(dealsFitCalls: true),
      playerParams: HeuristicParams.tuned,
      player: network,
      caller: network,
      adviser: network,
      adviserDeals: (spec.playouts ?? SearchBot.maxDeals).toDouble(),
    );
  }

  /// The bot id of this bot in a [BotSpec].
  static const String id = 'expert';

  /// The place of this bot on the ladder of bot levels: above the 2 levels
  /// of the search bot, which the app numbers 2 and 3.
  static const int level = 4;

  @override
  final BotSpec spec;

  final ExpertOptions options;

  /// The numbers of the rules of the heuristic bot in the playouts.
  final HeuristicParams playerParams;

  /// The player that decides on Grand Tichu and on the Tichu call before
  /// the exchange in place of the playouts, or null.
  final RoundPlayer? caller;

  /// The network bot whose values of the moves count in the search of a
  /// play as the results of [adviserDeals] more deals, or null. With an
  /// adviser the bot also calls Tichu at its first play when the adviser
  /// does.
  final NeuralBot? adviser;

  // The heuristic bot whose move the adviser was trained to compare with.
  late final HeuristicBot _rule = HeuristicBot(
    BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: spec.seed),
    params: playerParams,
  );

  /// The weight of the values of the [adviser], in deals, for a search
  /// that plays all the playouts of its deal limit. A search by time that
  /// plays a part of them gives the values that part of the weight.
  final double adviserDeals;

  final SearchClock _startClock;

  /// The candidates, the deals and the playouts are those of the search
  /// bot.
  final SearchBot _search;

  final RoundPlayer _player;

  /// Names the cost of a hand for [dealFittingCalls]. Its numbers are the
  /// tuned ones: the curve of the call chance was measured with them.
  static final HeuristicBot _judge = HeuristicBot(
    const BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: 0),
    params: HeuristicParams.tuned,
  );

  /// The deals of a search of this bot are its playouts by the number of
  /// its candidates: the deal limit for a search that played all its
  /// playouts, and less for a search that the time limit ended. With
  /// halving the candidates that stay in play more deals than that.
  @override
  int? get fewestDeals => _fewestDeals;
  int? _fewestDeals;

  @override
  int get searches => _searches;
  int _searches = 0;

  @override
  int get dealsPlayed => _dealsPlayed;
  int _dealsPlayed = 0;

  @override
  int get searchesEndedByTime => _searchesEndedByTime;
  int _searchesEndedByTime = 0;

  @override
  Future<Move?> chooseMove(BotRequest request) async => choose(request);

  /// The answer of [chooseMove] with no future.
  Move? choose(BotRequest request) {
    final view = request.view;
    final seat = view.seat;
    final budget = _Budget(spec, request, _startClock);
    switch (view.phase) {
      case Phase.grandTichu:
        if (caller != null) return caller!.choose(request);
        if (!options.searchGrandTichu || view.grandTichuDecided[seat]) {
          return _player.choose(request);
        }
        return GrandTichuDecision(
          _callIsBetter(request, budget, const GrandTichuDecision(true)),
        );
      case Phase.exchange:
        if (request.mustAct) return _player.choose(request);
        if (caller != null) return caller!.choose(request);
        if (!options.searchEarlyCalls) return _player.choose(request);
        if (!_mayCall(view) || view.exchanged.contains(true)) return null;
        return _callIsBetter(request, budget, const CallTichu())
            ? const CallTichu()
            : null;
      case Phase.playing || Phase.dragonGift:
        return _play(request, budget);
      case Phase.roundEnd || Phase.matchEnd:
        return _player.choose(request);
    }
  }

  /// True when the seat of [view] may call Tichu and a call makes sense:
  /// the partner has not called and no seat has finished.
  static bool _mayCall(SeatView view) =>
      view.calls[view.seat] == TichuCall.none &&
      view.hand.length == 14 &&
      view.calls[partnerOf(view.seat)] == TichuCall.none &&
      view.finishOrder.isEmpty;

  // -------------------------------------------------------------------------
  // The play

  Move? _play(BotRequest request, _Budget budget) {
    final view = request.view;
    final seat = view.seat;
    if (adviser != null) {
      // The adviser decides on the call at a turn of the seat, the search
      // on the play.
      if (view.phase == Phase.playing &&
          view.turn == seat &&
          _mayCall(view) &&
          adviser!.choose(request) is CallTichu) {
        return const CallTichu();
      }
      final candidates = _search.candidatesOf(request, calls: false);
      if (candidates == null) return _player.choose(request, mayCall: false);
      return candidates[_searchMoves(request, candidates, budget, 1)];
    }
    if (!options.searchCalls) {
      final candidates = _search.candidatesOf(request);
      if (candidates == null) return _player.choose(request);
      return candidates[_searchMoves(request, candidates, budget, 1)];
    }

    // The call comes right before the first play: as late as the rules
    // allow, so the bot knows the most and the other seats the least.
    if (view.phase == Phase.playing &&
        request.mustAct &&
        view.turn == seat &&
        _mayCall(view)) {
      final play = _player.choose(request, mayCall: false);
      if (play is PlayCards) {
        final afterCall = _player.choose(
          BotRequest(
            view: SearchBot.withCall(view),
            mustAct: true,
            budget: request.budget,
          ),
          mayCall: false,
        );
        final requestSeed = requestSeedOf(spec.seed, request);
        final outcome = _run(
          arms: 2,
          deals: budget.playouts * _callFactor,
          budget: budget,
          share: 1 / 3,
          halving: false,
          playDeal: (deal, alive, sums) {
            final hands = _deal(
              view,
              Rng.forRound(requestSeed ^ _callSalt, deal),
            );
            final root = _search.rootOf(view, hands);
            sums[0] += _search.playOut(root, seat, play);
            sums[1] += _search.playOut(
              _apply(root, seat, const CallTichu()),
              seat,
              afterCall,
            );
          },
        );
        if (outcome.means[1] - outcome.means[0] > options.callMargin) {
          return const CallTichu();
        }
      }
    }
    final candidates = _search.candidatesOf(request, calls: false);
    if (candidates == null) return _player.choose(request, mayCall: false);
    return candidates[_searchMoves(request, candidates, budget, 1)];
  }

  /// The hands of one deal of the cards that the seat of [view] has not
  /// seen.
  List<List<Card>> _deal(SeatView view, Rng rng) => options.dealsFitCalls
      ? dealFittingCalls(view, rng, _judge)
      : dealUnseenCards(view, rng);

  /// Plays out [candidates] and returns the index of the best one.
  int _searchMoves(
    BotRequest request,
    List<Move?> candidates,
    _Budget budget,
    double share,
  ) {
    final view = request.view;
    final seat = view.seat;
    final requestSeed = requestSeedOf(spec.seed, request);
    final outcome = _run(
      arms: candidates.length,
      deals: budget.playouts,
      budget: budget,
      share: share,
      halving: options.halving,
      // The first candidate is the move of the heuristic bot.
      prior: adviser?.valuesOf(
        request,
        candidates,
        // The first candidate is the move of the player of the playouts,
        // which is another player with a network in the playouts.
        candidates.indexOf(_rule.choose(request, mayCall: false)),
      ),
      priorDeals: adviserDeals,
      playDeal: (deal, alive, sums) {
        // The same deal for every candidate: the luck of the deal cancels
        // out when two candidates are compared.
        final hands = _deal(view, Rng.forRound(requestSeed, deal));
        final root = _search.rootOf(view, hands);
        for (final i in alive) {
          sums[i] += _search.playOut(root, seat, candidates[i]);
        }
      },
    );
    final fewest = _fewestDeals;
    if (fewest == null || outcome.deals < fewest) _fewestDeals = outcome.deals;
    _searches++;
    _dealsPlayed += outcome.deals;
    if (outcome.endedByTime) _searchesEndedByTime++;
    return outcome.best;
  }

  // -------------------------------------------------------------------------
  // The calls before the first play

  /// Plays the whole round with [call] of the seat and without it, on deals
  /// of the cards that the seat has not seen. True when the call is better
  /// by more than the call margin.
  ///
  /// In a playout every other decision is the one of the heuristic bot. In
  /// the arm without the call the heuristic bot of the seat may still call
  /// Tichu later.
  bool _callIsBetter(BotRequest request, _Budget budget, Move call) {
    final view = request.view;
    final seat = view.seat;
    final requestSeed = requestSeedOf(spec.seed, request);
    final outcome = _run(
      arms: 2,
      deals: budget.playouts * _callFactor,
      budget: budget,
      share: 1,
      halving: false,
      playDeal: (deal, alive, sums) {
        final base = _beforeExchange(view, Rng.forRound(requestSeed, deal));
        sums[0] += _finishRound(base, seat);
        final called = base.copyWith(
          calls: [
            for (var other = 0; other < seatCount; other++)
              other == seat
                  ? (call is CallTichu ? TichuCall.tichu : TichuCall.grandTichu)
                  : base.calls[other],
          ],
        );
        sums[1] += _finishRound(called, seat);
      },
    );
    return outcome.means[1] - outcome.means[0] > options.callMargin;
  }

  /// A game state at the start of the exchange that fits [view], a view
  /// before the exchange: the seat holds the cards of its view, and with 8
  /// cards 6 more. A seat that called Grand Tichu holds 8 cards with which
  /// the heuristic bot calls it, when the deal finds such cards. A seat
  /// that has not decided on Grand Tichu decides as the heuristic bot does,
  /// on 8 of its cards. The seat of the view has made no call.
  GameState _beforeExchange(SeatView view, Rng rng) {
    final seat = view.seat;
    final held = List<bool>.filled(Card.count, false);
    for (final card in view.hand) {
      held[card.id] = true;
    }
    final pool = [
      for (var id = 0; id < Card.count; id++)
        if (!held[id]) Card(id),
    ];
    final hands = [
      for (var other = 0; other < seatCount; other++)
        other == seat ? [...view.hand] : <Card>[],
    ];
    final calls = [...view.calls];
    for (var other = 0; other < seatCount; other++) {
      if (other == seat || view.calls[other] != TichuCall.grandTichu) continue;
      for (var attempt = 0; attempt < _grandAttempts; attempt++) {
        rng.shuffle(pool);
        final first = pool.sublist(pool.length - 8);
        if (HeuristicBot.wantsGrandTichu(first, playerParams)) break;
      }
      hands[other].addAll(pool.sublist(pool.length - 8));
      pool.length -= 8;
    }
    rng.shuffle(pool);
    var next = 0;
    for (var other = 0; other < seatCount; other++) {
      final hand = hands[other];
      if (other != seat && hand.isEmpty) {
        final first = pool.sublist(next, next + 8);
        if (view.phase == Phase.grandTichu &&
            !view.grandTichuDecided[other] &&
            HeuristicBot.wantsGrandTichu(first, playerParams)) {
          calls[other] = TichuCall.grandTichu;
        }
      }
      while (hand.length < 14) {
        hand.add(pool[next++]);
      }
      hand.sort();
    }
    return GameState(
      setup: MatchSetup(seed: 0, targetPoints: view.targetPoints),
      roundIndex: view.roundIndex,
      totals: view.totals,
      rounds: view.rounds,
      phase: Phase.exchange,
      hands: hands,
      grandTichuDecided: const [true, true, true, true],
      calls: calls,
    );
  }

  /// Plays the round of [state], a state at the start of the exchange, to
  /// its end with the heuristic bot in every seat. [seat] has decided on
  /// its call before the exchange and is not asked for one. Returns the
  /// score of the round for the team of [seat] less the score of the other
  /// team.
  double _finishRound(GameState state, int seat) {
    Move? ask(int other, {required bool mustAct}) => _player.choose(
      BotRequest(
        view: viewFor(state, other),
        mustAct: mustAct,
        budget: Duration.zero,
      ),
    );
    for (var other = 0; other < seatCount; other++) {
      if (other == seat || state.calls[other] != TichuCall.none) continue;
      if (ask(other, mustAct: false) is CallTichu) {
        state = _apply(state, other, const CallTichu());
      }
    }
    for (var other = 0; other < seatCount; other++) {
      state = _apply(state, other, ask(other, mustAct: true)!);
    }
    return _search.playOut(state, seat, null);
  }

  // -------------------------------------------------------------------------
  // The stages of a search

  /// Plays [arms] arms on shared deals and returns their mean results.
  ///
  /// [playDeal] plays the deal with the given number for the arms that are
  /// still in and adds each result to the sum of its arm. [deals] is the
  /// number of deals of a search in which every arm plays every deal: the
  /// search plays at most [deals] times [arms] playouts. With [halving] the
  /// playouts are split into stages of the same size, and after each stage
  /// the worse half of the arms is out. A search by time ends at [share] of
  /// what is left of the budget.
  ///
  /// [prior] is a value of each arm that counts as the results of
  /// [priorDeals] more deals when the arms are compared.
  _Outcome _run({
    required int arms,
    required int deals,
    required _Budget budget,
    required double share,
    required bool halving,
    required void Function(int deal, List<int> alive, List<double> sums)
    playDeal,
    List<double>? prior,
    double priorDeals = 0,
  }) {
    final sums = List<double>.filled(arms, 0);
    // The sum of an arm with its prior value as [priorWeight] more deals.
    var priorWeight = priorDeals;
    double total(int i) =>
        prior == null ? sums[i] : sums[i] + priorWeight * prior[i];

    final played = List<int>.filled(arms, 0);
    var alive = [for (var i = 0; i < arms; i++) i];
    var stages = 1;
    if (halving) {
      while (1 << stages < arms) {
        stages++;
      }
    }
    final most = deals * arms;
    final elapsed = budget.elapsed;
    final end = elapsed == null
        ? null
        : elapsed() + (budget.limit - elapsed()) * share;
    var done = 0;
    var playouts = 0;
    var endedByTime = false;
    var longest = Duration.zero;
    for (var stage = 0; stage < stages; stage++) {
      // The playouts that may be used up at the end of this stage.
      final stageMost = most * (stage + 1) ~/ stages;
      if (elapsed == null) {
        do {
          playDeal(done++, alive, sums);
          playouts += alive.length;
        } while (playouts + alive.length <= stageMost);
      } else {
        var used = elapsed();
        final stageEnd = used + (end! - used) * (1 / (stages - stage));
        do {
          playDeal(done++, alive, sums);
          playouts += alive.length;
          final now = elapsed();
          if (now - used > longest) longest = now - used;
          used = now;
        } while (playouts + alive.length <= stageMost &&
            used + longest <= stageEnd);
        if (playouts + alive.length <= stageMost) endedByTime = true;
      }
      for (final i in alive) {
        played[i] = done;
      }
      if (elapsed != null) {
        // A search by time that has played a part of the playouts of its
        // deal limit gives the prior values that part of their weight. So
        // they weigh as much against the deals played as in a search by
        // count, whatever the deal limit is.
        priorWeight = priorDeals * playouts / (most * (stage + 1) / stages);
      }
      if (alive.length > 1) {
        // Every arm that is in has played the same deals, so the sums
        // compare. Of equal sums the earlier arm stays: the move of the
        // heuristic bot is the first one.
        alive.sort((a, b) {
          final order = total(b).compareTo(total(a));
          return order != 0 ? order : a - b;
        });
        alive = alive.sublist(0, (alive.length + 1) ~/ 2)..sort();
      }
    }
    var best = alive.first;
    for (final i in alive) {
      if (total(i) > total(best)) best = i;
    }
    return _Outcome(
      [for (var i = 0; i < arms; i++) sums[i] / played[i]],
      best,
      (playouts / arms).round(),
      endedByTime: endedByTime,
    );
  }

  static GameState _apply(GameState state, int seat, Move move) {
    final result = apply(state, seat, move);
    if (result is Accepted) return result.state;
    throw StateError('playout: seat $seat, $move: $result');
  }
}

/// The deals of a decision on a call, for each deal of the playout count:
/// a call is worth 100 or 200 points, and the 2 arms are cheap.
const int _callFactor = 2;

/// How many times the deal looks for 8 cards with which the heuristic bot
/// calls Grand Tichu, for a seat that has called it.
const int _grandAttempts = 300;

/// Makes the deals of a decision on a call differ from those of the move.
const int _callSalt = 0x5bd1e995;

/// The limits of the searches of one request.
final class _Budget {
  _Budget(BotSpec spec, BotRequest request, SearchClock startClock)
    : playouts = spec.playouts ?? SearchBot.maxDeals,
      elapsed = spec.playouts != null && spec.budget == null
          ? null
          : startClock() {
    final own = spec.budget;
    var budget = own != null && own < request.budget ? own : request.budget;
    // The table asks for an optional move before it asks the seat on turn,
    // so this search makes the next move wait.
    if (!request.mustAct) budget ~/= 4;
    limit = budget * 9 ~/ 10;
  }

  /// The deal limit of a search of the moves.
  final int playouts;

  /// The clock of a search by time, null for a search by count.
  final Duration Function()? elapsed;

  /// The time at which a search by time ends.
  late final Duration limit;
}

final class _Outcome {
  const _Outcome(
    this.means,
    this.best,
    this.deals, {
    required this.endedByTime,
  });

  /// The mean result of each arm over the deals that it played.
  final List<double> means;

  /// The arm with the best result among the arms of the last stage.
  final int best;

  /// The playouts of the search by the number of its arms, rounded: the
  /// deals of a search in which every arm plays every deal.
  final int deals;

  /// True when the time ended a stage before its playouts were played.
  final bool endedByTime;
}

Duration Function() _startStopwatch() {
  final watch = Stopwatch()..start();
  return () => watch.elapsed;
}
