import 'dart:async';
import 'dart:collection';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'game_session.dart';
import 'seat_driver.dart';
import 'simulation.dart' show BotFactory;
import 'table.dart';

/// Starts a timer that calls [callback] once after [duration]. The clock of
/// the bot pace: a test passes a function with fake time.
typedef TimerFactory = Timer Function(
  Duration duration,
  void Function() callback,
);

/// A game session that runs the table on this phone (AD-4, AD-6): the seat
/// of its player, and a bot at each other seat of a solo match. The host of
/// a Bluetooth table has more human seats: a joiner plays each of them, and
/// the host passes the moves of a joiner on with [sendFor] (E03).
///
/// The match starts in the constructor. The session runs a [Table]; only
/// the table makes the game state go on.
///
/// Bot pace: the answer of a bot in the phases `playing` and `dragonGift`
/// reaches the table at the earliest [botPace] after the last published
/// view. So a player sees each bot move for that time before the next bot
/// move (E01-REQ-32). The other bot moves (Grand Tichu answers, exchange
/// cards, "ready for the next round") and a request about optional moves
/// that a bot declines are not held back.
///
/// The pace does not hold a move of the human back, with one exception: a
/// bot that plays a bomb out of turn or calls Tichu. The table asks the
/// bots about such moves before it asks the human seat, so the move of the
/// human waits until the move of the bot is on the table. The engine then
/// checks the move of the human against the new game state.
///
/// The wait lies inside the request of the table to the bot, so the table
/// gets a time limit of [botTimeLimit] plus [botPace]. A bot that needs
/// longer than [botTimeLimit] for its own answer still gets a bot fault and
/// the fallback move (INV-6): the session keeps its late answer back until
/// the limit of the table ends. The session tells the table when the bot
/// answered, so the thinking time that the table measures has no pace in it
/// (E02-REQ-10); see [botReport].
final class LocalGameSession implements GameSession {
  /// A session for [seat] in a new match.
  ///
  /// [playerName] is the name in the holder of [seat]. [otherHumans] names
  /// the holder of each other seat that a human plays; a solo match has
  /// none. [bots] names the bot of each seat that is left, and of no other
  /// seat. The session calls [log] with each log line of the table and
  /// [createTimer] for each wait of the bot pace.
  ///
  /// The session calls [onSnapshot] with each table snapshot: the first one
  /// in the constructor, and one after each accepted move. The app saves
  /// the match there (AD-8). A screen reads [view] and never the snapshot:
  /// the snapshot holds the cards of every seat.
  LocalGameSession({
    required MatchSetup setup,
    required Map<int, BotSpec> bots,
    int seat = 0,
    String playerName = '',
    Map<int, HumanHolder> otherHumans = const {},
    Duration botPace = defaultBotPace,
    Duration botTimeLimit = Table.defaultBotTimeLimit,
    Duration? botBudget,
    BotFactory botFactory = createBot,
    TimerFactory createTimer = Timer.new,
    void Function(String line)? log,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) : this._(
         setup: setup,
         bots: bots,
         seat: seat,
         playerName: playerName,
         otherHumans: otherHumans,
         botPace: botPace,
         botTimeLimit: botTimeLimit,
         botBudget: botBudget,
         botFactory: botFactory,
         createTimer: createTimer,
         log: log,
         onSnapshot: onSnapshot,
       );

  /// A session that goes on from [snapshot]: a saved match (E01-REQ-38).
  ///
  /// [snapshot] must hold one human seat and a bot at each other seat. The
  /// session plays the human seat. Its first view shows [snapshot] with
  /// the same state version, and the state version counts on from there.
  /// Each bot is built again from its specification in [snapshot]. In the
  /// phases `playing` and `dragonGift` the first bot move comes [botPace]
  /// after the start, so the player sees the table as it was saved.
  ///
  /// The other parameters are those of [LocalGameSession.new].
  factory LocalGameSession.resume(
    TableSnapshot snapshot, {
    Duration botPace = defaultBotPace,
    Duration botTimeLimit = Table.defaultBotTimeLimit,
    Duration? botBudget,
    BotFactory botFactory = createBot,
    TimerFactory createTimer = Timer.new,
    void Function(String line)? log,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) {
    int? seat;
    var playerName = '';
    final bots = <int, BotSpec>{};
    for (var s = 0; s < snapshot.holders.length; s++) {
      switch (snapshot.holders[s]) {
        case HumanHolder(:final name):
          if (seat != null) {
            throw ArgumentError.value(
              snapshot,
              'snapshot',
              'must hold one human seat, and the seats $seat and $s are',
            );
          }
          seat = s;
          playerName = name;
        case BotHolder(:final spec):
          bots[s] = spec;
      }
    }
    if (seat == null || bots.length != seatCount - 1) {
      throw ArgumentError.value(
        snapshot,
        'snapshot',
        'must hold one human seat and 3 bot seats',
      );
    }
    return LocalGameSession._(
      resumeFrom: snapshot,
      bots: bots,
      seat: seat,
      playerName: playerName,
      botPace: botPace,
      botTimeLimit: botTimeLimit,
      botBudget: botBudget,
      botFactory: botFactory,
      createTimer: createTimer,
      log: log,
      onSnapshot: onSnapshot,
    );
  }

  /// Builds the drivers and the table and starts the match: a new one from
  /// [setup], or the match of [resumeFrom].
  LocalGameSession._({
    required Map<int, BotSpec> bots,
    required this.seat,
    required String playerName,
    required this.botPace,
    required this.botTimeLimit,
    required Duration? botBudget,
    required this._botFactory,
    required this.createTimer,
    required void Function(String line)? log,
    required void Function(TableSnapshot snapshot)? onSnapshot,
    Map<int, HumanHolder> otherHumans = const {},
    MatchSetup? setup,
    TableSnapshot? resumeFrom,
  }) : _onTableSnapshot = onSnapshot,
       _resumed = resumeFrom != null {
    RangeError.checkValueInInterval(seat, 0, seatCount - 1, 'seat');
    if (botPace.isNegative) {
      throw ArgumentError.value(botPace, 'botPace', 'must not be negative');
    }
    for (final s in otherHumans.keys) {
      if (s < 0 || s >= seatCount || s == seat) {
        throw ArgumentError.value(
          otherHumans,
          'otherHumans',
          'seat $s is no seat of another human',
        );
      }
    }
    final drivers = <SeatDriver>[];
    for (var s = 0; s < seatCount; s++) {
      final human = s == seat ? HumanHolder(playerName) : otherHumans[s];
      if (human != null) {
        drivers.add(_humans[s] = _HumanSeat(s, human, this));
        continue;
      }
      final spec = bots[s];
      if (spec == null) {
        throw ArgumentError.value(bots, 'bots', 'no bot for seat $s');
      }
      final bot = _bots[s] = _botFactory(spec);
      drivers.add(_PacedBotDriver(BotDriver(bot), this));
    }
    final botSeats = seatCount - _humans.length;
    if (bots.length != botSeats) {
      throw ArgumentError.value(bots, 'bots', 'must name $botSeats bot seats');
    }
    // The pace wait is part of each bot request of the table.
    final tableTimeLimit = botTimeLimit + botPace;
    final tableBudget =
        botBudget ??
        (botTimeLimit < Table.defaultBotBudget
            ? botTimeLimit
            : Table.defaultBotBudget);
    _table = resumeFrom == null
        ? Table(
            setup: setup!,
            drivers: drivers,
            botTimeLimit: tableTimeLimit,
            botThinkingLimit: botTimeLimit,
            botBudget: tableBudget,
            onSnapshot: _onSnapshot,
            log: log,
          )
        : Table.resume(
            snapshot: resumeFrom,
            drivers: drivers,
            botTimeLimit: tableTimeLimit,
            botThinkingLimit: botTimeLimit,
            botBudget: tableBudget,
            onSnapshot: _onSnapshot,
            log: log,
          );
    final first = _table.snapshot;
    _state = first.state;
    _view = SessionView.of(first, seat);
    // A resumed match in the middle of a round: the player sees the saved
    // table for the bot pace before the first bot move.
    if (_isPaced(first.state.phase)) _closeGate();
    _onTableSnapshot?.call(first);
    done = _table.run().then(
      (state) {
        _ended = true;
        _openGate();
        _pumpAll();
        return state;
      },
      onError: (Object error, StackTrace stackTrace) {
        _ended = true;
        _openGate();
        // The moves that wait get no answer: the screen shows the failure.
        _dropSends();
        if (!_disposed) {
          _failure = error;
          log?.call('the match stopped on an error: $error\n$stackTrace');
          for (final listener in [..._listeners]) {
            listener();
          }
        }
        Error.throwWithStackTrace(error, stackTrace);
      },
    );
  }

  /// A solo match: the player at seat 0 and a bot at each other seat.
  ///
  /// [botIds] names the bot of a bot seat (1, 2 or 3) by its bot id, see
  /// `createBot`. A seat with no entry gets the random bot. The bot of seat
  /// `s` gets the seed `seed * 4 + s`, as in the simulation, and the level
  /// of its bot id in `botLevels`. Its specification holds no playout
  /// count and no time budget. A caller that wants a level of its own, a
  /// time budget or its own bot factory passes the whole bot
  /// specifications to [LocalGameSession.new], as the app does.
  ///
  /// Throws an [ArgumentError] when [botIds] names another seat or a bot id
  /// that `createBot` does not know.
  factory LocalGameSession.solo({
    required int seed,
    Map<int, String> botIds = const {},
    int targetPoints = 1000,
    String playerName = '',
    Duration botPace = defaultBotPace,
    TimerFactory createTimer = Timer.new,
    void Function(String line)? log,
    void Function(TableSnapshot snapshot)? onSnapshot,
  }) {
    for (final s in botIds.keys) {
      if (s < 1 || s >= seatCount) {
        throw ArgumentError.value(botIds, 'botIds', 'seat $s is no bot seat');
      }
    }
    final bots = <int, BotSpec>{};
    for (var s = 1; s < seatCount; s++) {
      final botId = botIds[s] ?? RandomBot.id;
      final level = botLevels[botId];
      if (level == null) {
        throw ArgumentError.value(
          botIds,
          'botIds',
          'unknown bot $botId for seat $s',
        );
      }
      bots[s] = BotSpec(botId: botId, level: level, seed: seed * 4 + s);
    }
    return LocalGameSession(
      setup: MatchSetup(seed: seed, targetPoints: targetPoints),
      bots: bots,
      playerName: playerName,
      botPace: botPace,
      createTimer: createTimer,
      log: log,
      onSnapshot: onSnapshot,
    );
  }

  /// How long a player sees a bot move before the next bot move.
  static const Duration defaultBotPace = Duration(seconds: 1);

  @override
  final int seat;

  /// The least time between a view in the phases `playing` and `dragonGift`
  /// and the next bot move. Zero for no wait.
  final Duration botPace;

  /// The time that a bot has for its own answer (INV-6).
  final Duration botTimeLimit;

  /// Completes with the last game state when the match ends or the session
  /// is disposed. Completes with an error when a bot throws: an exception
  /// is a bug, and the match does not go on. The same error is [failure].
  late final Future<GameState> done;

  @override
  Object? get failure => _failure;
  Object? _failure;

  /// True for a session that goes on from a saved match.
  final bool _resumed;

  /// The bot report of the session (E02-REQ-10): for each bot seat the
  /// longest thinking time, with no bot pace in it, and the number of bot
  /// faults since the session started.
  ///
  /// A bot that does not answer within [botTimeLimit] has a fault, and the
  /// time limit counts as its thinking time.
  ///
  /// It also has the number of moves of each bot at its turn and their
  /// thinking time together.
  ///
  /// A seat whose bot is a [DealCounter] also has the counts of the
  /// searches of that bot (OKR-4). The session asks the bot for the
  /// numbers here, and nothing else reads them.
  @override
  BotReport get botReport {
    final longest = _table.longestBotMove;
    final moves = _table.botMoves;
    final moveTime = _table.botMoveTime;
    final faults = _table.faults;
    return BotReport(
      seats: {
        for (var s = 0; s < seatCount; s++)
          if (_bots[s] case final bot?)
            s: BotSeatReport(
              longestThinkingTime: longest[s] < botTimeLimit
                  ? longest[s]
                  : botTimeLimit,
              faults: faults.where((fault) => fault.seat == s).length,
              moves: moves[s],
              thinkingTime: moveTime[s],
              fewestDeals: _counterOf(bot)?.fewestDeals,
              searches: _counterOf(bot)?.searches ?? 0,
              dealsPlayed: _counterOf(bot)?.dealsPlayed ?? 0,
              searchesEndedByTime: _counterOf(bot)?.searchesEndedByTime ?? 0,
            ),
      },
      resumed: _resumed,
    );
  }

  static DealCounter? _counterOf(Bot bot) => switch (bot) {
    final DealCounter counter => counter,
    _ => null,
  };

  /// Starts each wait of the bot pace.
  final TimerFactory createTimer;

  /// Gets each table snapshot, see [LocalGameSession.new].
  final void Function(TableSnapshot snapshot)? _onTableSnapshot;

  /// Builds the bot of a seat, also of a seat that gets a bot during the
  /// match, see [replaceHolder].
  final BotFactory _botFactory;

  late final Table _table;

  /// The human seats, by seat number: [seat] and the seats of the other
  /// humans.
  final Map<int, _HumanSeat> _humans = {};

  /// The bot of each bot seat, by seat number.
  final Map<int, Bot> _bots = {};
  final List<void Function()> _listeners = [];

  late GameState _state;
  late SessionView _view;
  bool _disposed = false;

  /// True when the loop of the table has returned.
  bool _ended = false;

  /// Closed while a bot move must wait for the pace; null when open.
  Completer<void>? _gate;
  Timer? _gateTimer;

  @override
  SessionView get view => _view;

  @override
  void addListener(void Function() listener) => _listeners.add(listener);

  @override
  void removeListener(void Function() listener) => _listeners.remove(listener);

  @override
  Future<RejectReason?> send(Move move) => sendFor(seat, move);

  /// Proposes [move] for [seat]: the seat of the session or the seat of
  /// one of the other humans. The host of a table passes the proposal of a
  /// joiner on with it (E03-REQ-13).
  ///
  /// The rules are those of [send]: the future completes with null after
  /// the snapshot of the accepted move went to `onSnapshot`, or with the
  /// reason of the rules engine. The moves of one seat reach the table one
  /// after the other. Throws a [StateError] after [dispose] and an
  /// [ArgumentError] when no human of this session holds [seat].
  Future<RejectReason?> sendFor(int seat, Move move) {
    if (_disposed) throw StateError('the session is disposed');
    final human = _humans[seat];
    if (human == null) {
      throw ArgumentError.value(seat, 'seat', 'no human seat of the session');
    }
    return human.send(move);
  }

  /// True while the match goes on: it has not ended, it has not stopped on
  /// an error, and the session is not disposed. Only then [replaceHolder]
  /// takes a change.
  bool get running => !_disposed && !_ended;

  /// Gives [seat] a new holder during the match (AD-4): a human that waits
  /// for its player, a human with its player, or a stand-in bot. The host
  /// of a table calls this when a player drops or comes back (E03-REQ-19,
  /// E03-REQ-20, E03-REQ-22); the host owns the rules about when a change
  /// is allowed.
  ///
  /// The next table snapshot has [holder] at the seat and a state version
  /// that is 1 higher. A human holder gives a seat that [sendFor] serves. A
  /// bot holder gives a bot of the bot factory of the session, with the bot
  /// pace of its other bots. The moves of an old human seat that have no
  /// answer are dropped: their futures do not complete, and the table
  /// applies no later move of the old holder (E03-REQ-28).
  ///
  /// Throws an [ArgumentError] for the seat of the session and for a seat
  /// that is not 0 to 3, and a [StateError] after [dispose] and after the
  /// end of the match.
  void replaceHolder(int seat, SeatHolder holder) {
    if (_disposed) throw StateError('the session is disposed');
    if (_ended) throw StateError('the match has ended');
    if (seat < 0 || seat >= seatCount || seat == this.seat) {
      throw ArgumentError.value(seat, 'seat', 'no seat of another player');
    }
    // The bot factory throws for a specification that names no bot: the
    // seat then stays as it is.
    final bot = switch (holder) {
      HumanHolder() => null,
      BotHolder(:final spec) => _botFactory(spec),
    };
    _humans.remove(seat)?.dropSends();
    _bots.remove(seat);
    final SeatDriver driver;
    switch (holder) {
      case HumanHolder():
        driver = _humans[seat] = _HumanSeat(seat, holder, this);
      case BotHolder(:final standInFor):
        _bots[seat] = bot!;
        driver = _PacedBotDriver(BotDriver(bot, standInFor: standInFor), this);
    }
    _table.replaceDriver(seat, driver);
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _listeners.clear();
    _dropSends();
    _table.stop();
    _openGate();
  }

  // -------------------------------------------------------------------------
  // Moves of the humans

  /// Lets each human seat hand its first waiting move to the table.
  void _pumpAll() {
    for (final human in _humans.values) {
      human.pump();
    }
  }

  /// Forgets the moves that wait: they get no answer.
  void _dropSends() {
    for (final human in _humans.values) {
      human.dropSends();
    }
  }

  void _onSnapshot(TableSnapshot snapshot) {
    // `run` publishes the first snapshot again.
    if (snapshot.stateVersion == _view.stateVersion) return;
    // A disposed session shows and saves nothing more. The table can still
    // apply one move in the moment of its stop.
    if (_disposed) return;
    _state = snapshot.state;
    _view = SessionView.of(snapshot, seat);
    _onTableSnapshot?.call(snapshot);
    for (final human in _humans.values) {
      human.onSnapshot(snapshot);
    }

    if (_isPaced(snapshot.state.phase)) {
      _closeGate();
    } else {
      _openGate();
    }
    for (final listener in [..._listeners]) {
      if (_disposed) return;
      listener();
    }
    _pumpAll();
  }

  // -------------------------------------------------------------------------
  // Bot pace

  /// True for the phases in which a bot move waits for the pace.
  static bool _isPaced(Phase phase) =>
      phase == Phase.playing || phase == Phase.dragonGift;

  /// Starts the wait of the bot pace, from now.
  ///
  /// The table cancels every open request before it publishes a snapshot,
  /// so a bot answer that still waits at the old gate is stale: the old
  /// gate opens, and the table drops that answer.
  void _closeGate() {
    _openGate();
    if (botPace == Duration.zero || _disposed) return;
    final gate = _gate = Completer<void>();
    _gateTimer = createTimer(botPace, () {
      if (identical(_gate, gate)) {
        _gate = null;
        _gateTimer = null;
      }
      if (!gate.isCompleted) gate.complete();
    });
  }

  void _openGate() {
    _gateTimer?.cancel();
    _gateTimer = null;
    final gate = _gate;
    _gate = null;
    if (gate != null && !gate.isCompleted) gate.complete();
  }
}

/// A move of `send` or `sendFor` that waits for its answer.
final class _PendingSend {
  _PendingSend(this.move);

  final Move move;
  final Completer<RejectReason?> completer = Completer();

  /// The game state of the request that took the move to the table. Null
  /// while the move waits for a request.
  GameState? sentOn;
}

/// One human seat of a local session: the driver that the table asks, and
/// the moves of the player of the seat that have no answer yet. The seat of
/// the session and the seat of each other human have one.
///
/// The driver keeps the open request of the table until the seat has a
/// move for it.
final class _HumanSeat implements SeatDriver {
  _HumanSeat(this.seat, this.holder, this._session);

  final int seat;

  @override
  final HumanHolder holder;
  final LocalGameSession _session;

  /// The open request, or null.
  MoveRequest? _request;
  Completer<Move?>? _answer;

  /// The moves that have no answer yet. Only the first one can be with the
  /// table.
  final Queue<_PendingSend> _sends = Queue();

  /// Takes [move] into the queue of the seat, see [LocalGameSession.send].
  Future<RejectReason?> send(Move move) {
    final pending = _PendingSend(move);
    _sends.add(pending);
    pump();
    return pending.completer.future;
  }

  void dropSends() => _sends.clear();

  /// True when the engine accepts a move of the seat in the game state of
  /// the session.
  bool get _hasLegalMove => seat == _session.seat
      ? _session._view.legalMoves.isNotEmpty
      : legalMoves(_session._state, seat).isNotEmpty;

  /// Hands the first waiting move to the table, or answers it at once when
  /// the table will not ask the seat.
  void pump() {
    while (_sends.isNotEmpty && !_session._disposed) {
      final pending = _sends.first;
      // The table has the move: its answer is a new snapshot or a
      // rejection.
      if (pending.sentOn != null) return;
      final request = _request;
      if (request != null) {
        pending.sentOn = request.state;
        final answer = _answer!;
        _request = null;
        _answer = null;
        answer.complete(pending.move);
        return;
      }
      // The table asks a human seat whenever the seat has a legal move. The
      // request can come a moment later: the table first asks the bots
      // about their optional moves.
      if (!_session._ended && _hasLegalMove) return;
      // No request will come: the answer is the reason of a dry `apply`.
      _sends.removeFirst();
      switch (apply(_session._state, seat, pending.move)) {
        case Rejected(:final reason):
          pending.completer.complete(reason);
        case Accepted():
          pending.completer.completeError(
            StateError('the table does not run and cannot take a move'),
            StackTrace.current,
          );
      }
    }
  }

  /// The table has a new game state: the move of the seat that was with
  /// the table is accepted, or it was dropped.
  void onSnapshot(TableSnapshot snapshot) {
    if (_sends.isEmpty) return;
    final pending = _sends.first;
    final sentOn = pending.sentOn;
    if (sentOn == null) return;
    // Was this the move of the seat? The table drops an answer that comes
    // in the same moment as the accepted move of another seat, and it gives
    // no sign of that. So the seat compares: the next state of its own move
    // is this state, or the move was dropped.
    final expected = apply(sentOn, seat, pending.move);
    if (expected is Accepted && expected.state == snapshot.state) {
      _sends.removeFirst();
      pending.completer.complete(null);
    } else {
      // Dropped: the move goes out again with the next request.
      pending.sentOn = null;
    }
  }

  @override
  Future<Move?> requestMove(MoveRequest request) {
    final answer = _answer = Completer<Move?>();
    _request = request;
    pump();
    return answer.future;
  }

  @override
  void cancelRequest() {
    _request = null;
    _answer = null;
  }

  @override
  void moveRejected(Move move, RejectReason reason) {
    if (_sends.isEmpty) return;
    final pending = _sends.removeFirst();
    pending.completer.complete(reason);
    // The table asks the seat again; the next move goes out with that
    // request.
  }
}

/// The driver of a bot seat in a local session: a [BotDriver] with the bot
/// pace.
final class _PacedBotDriver implements SeatDriver {
  _PacedBotDriver(this._inner, this._session);

  final BotDriver _inner;
  final LocalGameSession _session;

  @override
  SeatHolder get holder => _inner.holder;

  @override
  Future<Move?> requestMove(MoveRequest request) async {
    final watch = Stopwatch()..start();
    final move = await _inner.requestMove(request);
    // The thinking time of the bot ends here: the wait of the bot pace is
    // not in it (E02-REQ-10).
    request.botAnswered?.call();
    if (watch.elapsed >= _session.botTimeLimit) {
      // Late. The limit of the table is longer by the bot pace, so the
      // table would still take this answer. No answer: the table records
      // the timeout and plays the fallback move.
      return Completer<Move?>().future;
    }
    // The bot declines its optional moves: nothing to show, no wait.
    if (move == null) return null;
    final phase = request.state.phase;
    if (phase == Phase.playing || phase == Phase.dragonGift) {
      await _session._gate?.future;
    }
    return move;
  }

  @override
  void cancelRequest() => _inner.cancelRequest();

  @override
  void moveRejected(Move move, RejectReason reason) =>
      _inner.moveRejected(move, reason);
}
