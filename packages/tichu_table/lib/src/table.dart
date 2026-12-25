import 'dart:async';
import 'dart:collection';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'seat_driver.dart';

/// The schema version of the JSON form of a table snapshot (AD-8). The
/// game state and the move inside a snapshot carry the schema version of
/// the engine. A decoder accepts this value only.
///
/// Version 2: a snapshot holds no last move. The game state keeps the
/// finished tricks of the round, which carry what a screen needs of it.
const int tableSchemaVersion = 2;

/// What every phone shows of a table: the game state, who holds each seat,
/// and a version number that grows with every change (AD-5).
///
/// The JSON form of a snapshot is the saved match and the data on the link
/// (AD-8). No other code encodes game data.
final class TableSnapshot {
  const TableSnapshot({
    required this.stateVersion,
    required this.state,
    required this.holders,
  });

  /// Reads the JSON form that [toJson] writes.
  ///
  /// Throws a [FormatException] for an unknown schema version of the table
  /// form or of the game state in it, and for malformed input: a missing
  /// field, a wrong type, a value out of range, not 4 holders. No other
  /// exception leaves the decoder for bad input. The decoder does not
  /// prove that the rules can reach the game state.
  factory TableSnapshot.fromJson(Object? json) {
    const what = 'table snapshot';
    final object = JsonObject(json, what)
      ..checkSchemaVersion(tableSchemaVersion);
    return TableSnapshot(
      stateVersion: object.integer('stateVersion', min: 0),
      state: GameState.fromJson(object.value('state')),
      holders: jsonListOf(
        object.value('holders'),
        '$what.holders',
        (json, _) => SeatHolder.fromJson(json),
        length: seatCount,
      ),
    );
  }

  /// 0 for the first snapshot. The table adds 1 after each accepted move
  /// and each change of a seat holder.
  final int stateVersion;

  final GameState state;

  /// The holder of each seat: a human name or a bot specification.
  final List<SeatHolder> holders;

  /// The JSON form of the snapshot, with the schema version of the table
  /// form: plain maps, lists, numbers, strings, booleans and null, so
  /// `jsonEncode` needs no helper. The game state in it carries the schema
  /// version of the engine form.
  Map<String, Object?> toJson() => {
    schemaVersionKey: tableSchemaVersion,
    'stateVersion': stateVersion,
    'state': state.toJson(),
    'holders': [for (final holder in holders) holder.toJson()],
  };

  @override
  bool operator ==(Object other) {
    if (other is! TableSnapshot ||
        other.stateVersion != stateVersion ||
        other.state != state ||
        other.holders.length != holders.length) {
      return false;
    }
    for (var seat = 0; seat < holders.length; seat++) {
      if (other.holders[seat] != holders[seat]) return false;
    }
    return true;
  }

  @override
  int get hashCode => Object.hash(stateVersion, state, Object.hashAll(holders));

  @override
  String toString() =>
      'TableSnapshot(version $stateVersion, ${state.phase.name}, $holders)';
}

/// What a bot did wrong.
enum BotFaultKind {
  /// The bot gave no answer within the time limit of the table.
  timeout,

  /// The bot proposed a move that the engine rejected, it gave no move for
  /// a seat that must act, or it answered the request for a Tichu call with
  /// another move.
  illegalMove,
}

/// One fault of a bot. The table plays the fallback move of the engine for
/// a seat that must act, and the match goes on (INV-1, INV-6).
final class BotFault {
  const BotFault({
    required this.kind,
    required this.seat,
    required this.spec,
    required this.stateVersion,
    required this.mustAct,
    this.move,
    this.reason,
  });

  final BotFaultKind kind;
  final int seat;

  /// The specification of the bot.
  final BotSpec spec;

  /// The state version of the game state that the bot was asked about.
  final int stateVersion;

  /// True when the match waited for the seat. The table then played the
  /// fallback move. False for a request about optional moves: no move was
  /// played.
  final bool mustAct;

  /// The rejected move. Null for a timeout and for "no move".
  final Move? move;

  /// Why the engine rejected [move]. Null when [move] is null. Also null
  /// for exchange cards as the answer to the call request of the exchange:
  /// the engine accepts them, and the table takes only a Tichu call.
  final RejectReason? reason;

  @override
  String toString() {
    final what = switch (kind) {
      BotFaultKind.timeout => 'timeout',
      BotFaultKind.illegalMove when move == null => 'illegalMove (no move)',
      BotFaultKind.illegalMove when reason == null =>
        'illegalMove ($move: no Tichu call)',
      BotFaultKind.illegalMove => 'illegalMove ($move: ${reason!.name})',
    };
    return '$what, seat $seat, state version $stateVersion, $spec';
  }
}

/// A table: the one loop that runs a match (AD-4).
///
/// The loop asks the driver of a seat for a move, passes the move to the
/// rules engine and publishes a table snapshot. Only [run] makes the game
/// state go on, and only through `apply` of the engine.
///
/// One step of the loop:
///
/// 1. The table asks each bot seat that has optional moves (a Tichu call,
///    a bomb out of turn), in seat order, and takes the first move.
///    The call request of the exchange is such a request: while no seat has
///    given its exchange cards, the table asks each bot seat that has made
///    no call one time for a Tichu call, before it asks any seat for
///    exchange cards. The only move that the table takes as the answer is
///    `CallTichu`.
/// 2. Else it waits for the first answer among the seats that must act and
///    the human seats that have optional moves. Only one bot is asked at a
///    time, the first bot seat that must act, so a table of 4 bots asks its
///    bots in a fixed order and a match repeats from its seeds.
///    In the exchange the bots are asked for their cards when every human
///    seat has given its cards, so a human can call Tichu before the
///    exchange.
/// 3. The engine checks the move. A rejected move of a human goes back to
///    its driver and the wait goes on. A rejected or late move of a bot
///    becomes the fallback move of the engine, and the table records a bot
///    fault.
/// 4. The table cancels the other open requests, raises the state version
///    and publishes a snapshot.
///
/// An exception of a driver or a bot is a bug: [run] completes with it.
final class Table {
  /// A table for a new match. [drivers] holds the driver of each seat.
  ///
  /// The table stops waiting for a bot after [botTimeLimit]. [botBudget] is
  /// the time budget that each bot request carries; it defaults to 5 s or
  /// to the time limit if that is shorter. The table calls [onSnapshot] with
  /// each new snapshot and [log] with each log line.
  ///
  /// [botThinkingLimit] is the most that one move counts in [botMoveTime].
  /// It defaults to [botTimeLimit]. A caller whose drivers wait after the
  /// answer of the bot, so that its [botTimeLimit] holds that wait, gives
  /// the limit of the bot alone.
  Table({
    required MatchSetup setup,
    required List<SeatDriver> drivers,
    Duration botTimeLimit = defaultBotTimeLimit,
    Duration? botThinkingLimit,
    Duration? botBudget,
    void Function(TableSnapshot snapshot)? onSnapshot,
    void Function(String line)? log,
  }) : this._(
         state: newGame(setup),
         drivers: drivers,
         botTimeLimit: botTimeLimit,
         botThinkingLimit: botThinkingLimit ?? botTimeLimit,
         botBudget: botBudget,
         onSnapshot: onSnapshot,
         log: log,
       );

  /// A table for a match that goes on from [snapshot]: a saved match
  /// (AD-8).
  ///
  /// The table starts with the game state and the state version of
  /// [snapshot]. [run] publishes that snapshot first and then goes
  /// on; the state version counts on from there. [drivers] holds the driver
  /// of each seat. Their holders must equal the holders of [snapshot]: the
  /// same players go on. The other parameters are those of [Table.new].
  ///
  /// A bot is built again from its specification, so its random numbers
  /// start again at its seed. A resumed match need not equal the same match
  /// played without a stop.
  Table.resume({
    required TableSnapshot snapshot,
    required List<SeatDriver> drivers,
    Duration botTimeLimit = defaultBotTimeLimit,
    Duration? botThinkingLimit,
    Duration? botBudget,
    void Function(TableSnapshot snapshot)? onSnapshot,
    void Function(String line)? log,
  }) : this._(
         state: snapshot.state,
         version: snapshot.stateVersion,
         holders: snapshot.holders,
         drivers: drivers,
         botTimeLimit: botTimeLimit,
         botThinkingLimit: botThinkingLimit ?? botTimeLimit,
         botBudget: botBudget,
         onSnapshot: onSnapshot,
         log: log,
       );

  Table._({
    required this._state,
    required List<SeatDriver> drivers,
    required this.botTimeLimit,
    required this.botThinkingLimit,
    required Duration? botBudget,
    required this.onSnapshot,
    required this.log,
    this._version = 0,
    List<SeatHolder>? holders,
  }) : botBudget =
           botBudget ??
           (botTimeLimit < defaultBotBudget ? botTimeLimit : defaultBotBudget),
       _drivers = [...drivers] {
    if (drivers.length != seatCount) {
      throw ArgumentError.value(drivers, 'drivers', 'must hold 4 drivers');
    }
    if (this.botBudget > botTimeLimit) {
      throw ArgumentError.value(
        botBudget,
        'botBudget',
        'must not be longer than the time limit',
      );
    }
    if (holders != null) {
      if (holders.length != seatCount) {
        throw ArgumentError.value(holders, 'snapshot', 'must hold 4 holders');
      }
      for (var seat = 0; seat < seatCount; seat++) {
        if (drivers[seat].holder != holders[seat]) {
          throw ArgumentError.value(
            drivers,
            'drivers',
            'the holder of seat $seat is ${drivers[seat].holder}, and the '
                'snapshot names ${holders[seat]}',
          );
        }
      }
    }
  }

  /// The table plays the fallback move when a bot exceeds this time (INV-6).
  static const Duration defaultBotTimeLimit = Duration(seconds: 10);

  /// The Good bound of OKR-4. E02 sets the budget of its bots.
  static const Duration defaultBotBudget = Duration(seconds: 5);

  /// How long the table waits for the answer of a bot.
  final Duration botTimeLimit;

  /// The most that one move counts in [botMoveTime].
  final Duration botThinkingLimit;

  /// The time budget in each request to a bot.
  final Duration botBudget;

  /// Gets each new table snapshot, the first one at the start of [run].
  final void Function(TableSnapshot snapshot)? onSnapshot;

  /// Gets the log lines of the table. The table does not print.
  final void Function(String line)? log;

  final List<SeatDriver> _drivers;
  final List<BotFault> _faults = [];
  final List<Duration> _longestBotMove = List.filled(seatCount, Duration.zero);
  final List<int> _botMoves = List.filled(seatCount, 0);
  final List<Duration> _botMoveTime = List.filled(seatCount, Duration.zero);

  GameState _state;
  int _version;
  bool _started = false;
  bool _stopped = false;

  /// True when a driver was replaced or the table was stopped: the open
  /// step ends with no move.
  bool _interrupted = false;

  /// The bot seats that have answered the call request of the exchange of
  /// the round [_callRound]: the table asks a seat one time.
  final Set<int> _callAnswered = {};
  int _callRound = -1;

  /// The open request of each seat that has one.
  final Map<int, _OpenRequest> _open = {};

  /// The answers and timeouts of open requests that the loop has not
  /// handled yet.
  final Queue<_Event> _events = Queue();
  Completer<void>? _wake;
  int _requestCount = 0;

  /// The one timer of the time limit. It fires when the oldest bot request
  /// that was open at its start is late. A request that ends in time leaves
  /// the timer alone: a timer for each request costs a simulation a third
  /// of its run time.
  Timer? _watchdog;

  /// The table as it is now.
  TableSnapshot get snapshot => TableSnapshot(
    stateVersion: _version,
    state: _state,
    holders: List<SeatHolder>.unmodifiable([
      for (final driver in _drivers) driver.holder,
    ]),
  );

  /// The bot faults of the match so far, oldest first.
  List<BotFault> get faults => List<BotFault>.unmodifiable(_faults);

  /// The longest thinking time of the bot of each seat (OKR-4): the longest
  /// time from a request of the table to the answer of the bot. Zero for a
  /// seat whose bot was not asked, and for a human seat.
  ///
  /// A driver that holds the answer of its bot back tells the table when
  /// the bot answered, see [MoveRequest.botAnswered]: the wait after that is
  /// not in the time, also when the table cancels the request in this wait.
  /// The time of a bot that gives no answer counts up to the time limit of
  /// the table. The times are a measurement only: they do not change the
  /// match.
  List<Duration> get longestBotMove =>
      List<Duration>.unmodifiable(_longestBotMove);

  /// The number of requests that the bot of each seat got at its turn,
  /// when the seat had to act: its moves. A request for a move out of turn
  /// is not one of them. Zero for a human seat.
  List<int> get botMoves => List<int>.unmodifiable(_botMoves);

  /// The thinking time of the [botMoves] of each seat together, measured
  /// as [longestBotMove] is. A move counts with [botThinkingLimit] at most.
  List<Duration> get botMoveTime => List<Duration>.unmodifiable(_botMoveTime);

  /// Runs the match to its end and returns the last game state.
  ///
  /// Returns earlier, with a game state that is not at `matchEnd`, when
  /// [stop] is called. Completes with an error when a driver or a bot
  /// throws. Can be called once.
  Future<GameState> run() async {
    if (_started) throw StateError('run was already called');
    _started = true;
    _publish();
    try {
      while (!_stopped && _state.phase != Phase.matchEnd) {
        _interrupted = false;
        await _step();
        _cancelAll();
      }
    } finally {
      _cancelAll();
      _watchdog?.cancel();
      _watchdog = null;
    }
    return _state;
  }

  /// Ends [run] at once. The match stays where it is.
  void stop() {
    _stopped = true;
    _interrupt();
  }

  /// Gives [seat] a new driver, at any time (AD-4).
  ///
  /// The table cancels the open request of the old driver, raises the state
  /// version, publishes a snapshot with the new holder and asks the new
  /// driver when the seat has a move. The open requests of the other seats
  /// are cancelled too and asked again. The table applies no later move of
  /// the old driver (E03-REQ-28).
  void replaceDriver(int seat, SeatDriver driver) {
    RangeError.checkValidIndex(seat, _drivers, 'seat');
    // Every request ends before the snapshot. A driver that kept its
    // request open after it would answer a step that takes no answer, and
    // its move would be lost with no sign.
    _cancelAll();
    _drivers[seat] = driver;
    _version++;
    _publish();
    _interrupt();
  }

  // -------------------------------------------------------------------------
  // The loop

  /// One step: returns after one accepted move, or with no move when the
  /// step was interrupted.
  Future<void> _step() async {
    final state = _state;
    final actors = seatsToAct(state);
    bool hasOptionalMoves(int seat) =>
        !actors.contains(seat) && legalMoves(state, seat).isNotEmpty;

    // The call request: the exchange has not started, so a seat with no
    // call may call Tichu. The seat is also one of the seats that must act,
    // and the table asks it for its cards in (2).
    final callPhase =
        state.phase == Phase.exchange &&
        !state.exchanges.any((cards) => cards != null);
    if (callPhase && _callRound != state.roundIndex) {
      _callRound = state.roundIndex;
      _callAnswered.clear();
    }
    bool hasCallRequest(int seat) =>
        callPhase &&
        state.calls[seat] == TichuCall.none &&
        !_callAnswered.contains(seat);

    // (1) The optional moves of the bots, one seat after the other.
    for (var seat = 0; seat < seatCount; seat++) {
      if (!_isBot(seat)) continue;
      final callOnly = hasCallRequest(seat);
      if (!callOnly && !hasOptionalMoves(seat)) continue;
      _ask(seat, mustAct: false, callOnly: callOnly);
      final event = await _nextEvent();
      if (event == null || _interrupted) return;
      // An answer or a timeout ends the call request of the seat. A request
      // that was interrupted is asked again.
      if (callOnly) _callAnswered.add(seat);
      if (_handleBotAnswer(event)) return;
    }

    // (2) The seats that must act, and the optional moves of the humans.
    // In the exchange the bots give their cards after the humans: no seat
    // can call Tichu from the first given cards to the end of the exchange.
    final holdBots =
        state.phase == Phase.exchange && actors.any((seat) => !_isBot(seat));
    var botAsked = false;
    for (var seat = 0; seat < seatCount; seat++) {
      if (_isBot(seat)) {
        if (!botAsked && !holdBots && actors.contains(seat)) {
          _ask(seat, mustAct: true);
          botAsked = true;
        }
      } else if (actors.contains(seat)) {
        _ask(seat, mustAct: true);
      } else if (hasOptionalMoves(seat)) {
        _ask(seat, mustAct: false);
      }
    }
    while (true) {
      if (_open.isEmpty && _events.isEmpty) {
        throw StateError('no seat can move in ${state.phase.name}');
      }
      final event = await _nextEvent();
      // E03-REQ-28: an answer that was there already comes back one
      // microtask after the call. `replaceDriver` or `stop` can run in
      // between: the step then ends with no move.
      if (event == null || _interrupted) return;
      if (event.isBot) {
        if (_handleBotAnswer(event)) return;
        continue;
      }
      // (3) The proposal of a human.
      final seat = event.seat;
      event.rethrowError();
      final move = event.move;
      if (move == null) {
        if (event.mustAct) {
          throw StateError('the driver of seat $seat must act and gave none');
        }
        // The seat makes none of its optional moves in this game state.
        continue;
      }
      final result = apply(state, seat, move);
      switch (result) {
        case Accepted():
          _advance(result.state);
          return;
        case Rejected():
          // Back to the driver, and the wait goes on.
          _drivers[seat].moveRejected(move, result.reason);
          _ask(seat, mustAct: event.mustAct);
      }
    }
  }

  /// Handles the answer of a bot or its timeout. Returns true when the game
  /// state went on: with the move of the bot, or with the fallback move for
  /// a bot that must act.
  bool _handleBotAnswer(_Event event) {
    final seat = event.seat;
    event.rethrowError();
    final move = event.move;
    if (event.timedOut) {
      _recordFault(event, BotFaultKind.timeout);
    } else if (move == null) {
      if (!event.mustAct) return false;
      _recordFault(event, BotFaultKind.illegalMove);
    } else if (event.callOnly && move is! CallTichu) {
      // The call request asks for a call and nothing else. The engine would
      // accept exchange cards here, so the table does not play the move. It
      // asks the engine only for the reason of the fault.
      final result = apply(_state, seat, move);
      _recordFault(
        event,
        BotFaultKind.illegalMove,
        move: move,
        reason: result is Rejected ? result.reason : null,
      );
    } else {
      final result = apply(_state, seat, move);
      switch (result) {
        case Accepted():
          _advance(result.state);
          return true;
        case Rejected():
          _recordFault(
            event,
            BotFaultKind.illegalMove,
            move: move,
            reason: result.reason,
          );
      }
    }
    if (!event.mustAct) return false;
    final fallback = fallbackMove(_state, seat);
    final result = apply(_state, seat, fallback);
    if (result is! Accepted) {
      throw StateError(
        'the engine rejected its fallback move $fallback of seat $seat: '
        '$result',
      );
    }
    _advance(result.state);
    return true;
  }

  /// (4) The next game state: no request is open any more, and every phone
  /// gets a new snapshot.
  void _advance(GameState next) {
    _cancelAll();
    _state = next;
    _version++;
    _publish();
  }

  void _publish() => onSnapshot?.call(snapshot);

  void _recordFault(
    _Event event,
    BotFaultKind kind, {
    Move? move,
    RejectReason? reason,
  }) {
    final fault = BotFault(
      kind: kind,
      seat: event.seat,
      spec: event.botSpec!,
      stateVersion: _version,
      mustAct: event.mustAct,
      move: move,
      reason: reason,
    );
    _faults.add(fault);
    log?.call('bot fault: $fault');
  }

  // -------------------------------------------------------------------------
  // Requests

  bool _isBot(int seat) => _drivers[seat].holder is BotHolder;

  /// Opens a request to the driver of [seat]. With [callOnly] the request
  /// is the call request of the exchange.
  void _ask(int seat, {required bool mustAct, bool callOnly = false}) {
    assert(!_open.containsKey(seat));
    final driver = _drivers[seat];
    final holder = driver.holder;
    final botSpec = holder is BotHolder ? holder.spec : null;
    final id = ++_requestCount;
    final request = _OpenRequest(id, driver);
    _open[seat] = request;

    // The thinking time of the request ends once: where the driver says
    // that its bot has answered, else at the answer of the driver. A
    // request that the table has ended or cancelled before measures
    // nothing.
    void measure() {
      final watch = request.watch;
      if (watch == null || request.measured || _open[seat]?.id != id) return;
      request.measured = true;
      final time = watch.elapsed;
      if (time > _longestBotMove[seat]) _longestBotMove[seat] = time;
      if (mustAct) {
        _botMoves[seat]++;
        _botMoveTime[seat] += time < botThinkingLimit ? time : botThinkingLimit;
      }
    }

    void close(_Event event) {
      if (_open[seat]?.id != id) return;
      measure();
      _open.remove(seat);
      request.watch?.stop();
      _events.add(event);
      _wakeUp();
    }

    _Event event({Move? move, bool timedOut = false, Object? error}) => _Event(
      seat: seat,
      mustAct: mustAct,
      callOnly: callOnly,
      botSpec: botSpec,
      move: move,
      timedOut: timedOut,
      error: error,
    );

    if (botSpec != null) {
      request.watch = Stopwatch()..start();
      request.expire = () {
        close(event(timedOut: true));
        driver.cancelRequest();
      };
      _armWatchdog();
    }
    Future<Move?>.sync(
      () => driver.requestMove(
        MoveRequest(
          stateVersion: _version,
          state: _state,
          seat: seat,
          mustAct: mustAct,
          budget: botBudget,
          botAnswered: botSpec == null ? null : measure,
        ),
      ),
    ).then(
      (move) {
        // A bot that blocks its thread also blocks the timer of the limit,
        // so an answer can be late on arrival.
        final watch = request.watch;
        final late = watch != null && watch.elapsed >= botTimeLimit;
        close(late ? event(timedOut: true) : event(move: move));
      },
      onError: (Object error, StackTrace stackTrace) {
        if (_open[seat]?.id != id) {
          // The table dropped this request before: after a timeout (the
          // fault is recorded), a move of another seat or a new driver.
          log?.call('seat $seat: error after the end of a request: $error');
          return;
        }
        close(event(error: (error, stackTrace)));
      },
    );
  }

  /// Cancels the open request of [seat], if it has one.
  void _cancel(int seat) {
    final request = _open.remove(seat);
    if (request == null) return;
    request.driver.cancelRequest();
  }

  /// Starts the timer of the time limit when it does not run and a bot
  /// request is open.
  void _armWatchdog() {
    if (_watchdog != null) return;
    Duration? wait;
    for (final request in _open.values) {
      final watch = request.watch;
      if (watch == null) continue;
      final left = botTimeLimit - watch.elapsed;
      if (wait == null || left < wait) wait = left;
    }
    if (wait == null) return;
    // A timer counts whole milliseconds: round up, so that the request is
    // late when the timer fires.
    final milliseconds = wait.isNegative
        ? 0
        : (wait.inMicroseconds / 1000).ceil();
    _watchdog = Timer(Duration(milliseconds: milliseconds), () {
      _watchdog = null;
      for (final request in [..._open.values]) {
        final watch = request.watch;
        if (watch != null && watch.elapsed >= botTimeLimit) request.expire!();
      }
      _armWatchdog();
    });
  }

  /// Cancels every open request and drops the answers that are not handled.
  void _cancelAll() {
    for (final seat in [..._open.keys]) {
      _cancel(seat);
    }
    _events.clear();
  }

  /// The next answer or timeout of an open request. Null when the step was
  /// interrupted.
  Future<_Event?> _nextEvent() async {
    while (true) {
      if (_interrupted) return null;
      if (_events.isNotEmpty) return _events.removeFirst();
      final wake = _wake = Completer<void>();
      await wake.future;
    }
  }

  void _interrupt() {
    _interrupted = true;
    _wakeUp();
  }

  void _wakeUp() {
    final wake = _wake;
    _wake = null;
    if (wake != null && !wake.isCompleted) wake.complete();
  }
}

/// A request that waits for its answer.
final class _OpenRequest {
  _OpenRequest(this.id, this.driver);

  final int id;
  final SeatDriver driver;

  /// Measures the answer of a bot. Null for a human.
  Stopwatch? watch;

  /// True when the thinking time of the bot is taken, see
  /// [MoveRequest.botAnswered].
  bool measured = false;

  /// Ends the request of a bot as late. Null for a human.
  void Function()? expire;
}

/// The end of an open request: a move (or "no move"), a timeout or an
/// error.
final class _Event {
  const _Event({
    required this.seat,
    required this.mustAct,
    required this.callOnly,
    required this.botSpec,
    required this.move,
    required this.timedOut,
    required this.error,
  });

  final int seat;
  final bool mustAct;

  /// True for the call request of the exchange: the only move that the
  /// table takes is a Tichu call.
  final bool callOnly;

  /// The bot that was asked, or null for a human.
  final BotSpec? botSpec;
  final Move? move;
  final bool timedOut;
  final Object? error;

  bool get isBot => botSpec != null;

  /// An exception of a driver or a bot is a bug: the loop ends with it.
  void rethrowError() {
    final error = this.error;
    if (error != null) {
      final (Object cause, StackTrace stackTrace) =
          error as (Object, StackTrace);
      Error.throwWithStackTrace(cause, stackTrace);
    }
  }
}

/// What [runMatch] returns.
final class MatchReport {
  const MatchReport({
    required this.state,
    required this.faults,
    required this.longestBotMove,
  });

  /// The last game state.
  final GameState state;

  /// The bot faults of the match, oldest first.
  final List<BotFault> faults;

  /// The longest thinking time of the bot of each seat, see
  /// [Table.longestBotMove].
  final List<Duration> longestBotMove;

  /// True when the match reached its end.
  bool get finished => state.phase == Phase.matchEnd;

  /// Number of rounds that were scored.
  int get rounds =>
      state.phase == Phase.roundEnd || state.phase == Phase.matchEnd
      ? state.roundIndex + 1
      : state.roundIndex;
}

/// Runs one match on a new [Table] and returns its report.
///
/// With [maxRounds] the match stops when the round with that index starts
/// (so after [maxRounds] scored rounds); the report is then not `finished`.
/// The other parameters are those of [Table].
Future<MatchReport> runMatch({
  required MatchSetup setup,
  required List<SeatDriver> drivers,
  int? maxRounds,
  Duration botTimeLimit = Table.defaultBotTimeLimit,
  Duration? botBudget,
  void Function(TableSnapshot snapshot)? onSnapshot,
  void Function(String line)? log,
}) async {
  late final Table table;
  table = Table(
    setup: setup,
    drivers: drivers,
    botTimeLimit: botTimeLimit,
    botBudget: botBudget,
    log: log,
    onSnapshot: (snapshot) {
      onSnapshot?.call(snapshot);
      if (maxRounds != null && snapshot.state.roundIndex >= maxRounds) {
        table.stop();
      }
    },
  );
  final state = await table.run();
  return MatchReport(
    state: state,
    faults: table.faults,
    longestBotMove: table.longestBotMove,
  );
}
