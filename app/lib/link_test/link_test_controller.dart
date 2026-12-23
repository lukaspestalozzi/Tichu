import 'dart:async';
import 'dart:collection';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/ble_host_link.dart';
import '../ble/ble_joiner_link.dart';
import '../ble/ble_ports.dart';
import '../ble/table_finder.dart';
import '../storage.dart';
import 'measuring_link.dart';

/// What a phone does in the link test.
enum LinkTestRole {
  /// Nothing: the start of the link test.
  none,

  /// It hosts a table.
  host,

  /// It looks for the tables nearby.
  finder,

  /// It has joined a table, or it tries to.
  joiner,

  /// It has ended a role, and the radio still closes. No role starts until
  /// that is done.
  leaving,
}

/// Why a role of the link test ended or did not start. The screen turns it
/// into text.
enum LinkTestProblem {
  /// Bluetooth is off.
  bluetoothOff,

  /// The app may not use Bluetooth.
  noPermission,

  /// The phone cannot be a Bluetooth peripheral.
  noPeripheralMode,

  /// The radio did not do what the app asked for. The log has the reason.
  radioFailure,

  /// The host refused the phone: every seat is held.
  tableFull,

  /// The host refused the phone: it runs another version of the app.
  versionMismatch,

  /// The host closed the table.
  tableEnded,

  /// The phone had no link to the host for too long, or it could not read
  /// what the host sent.
  tableLost,
}

/// The link test (E03-REQ-35): a phone hosts or joins a table over
/// Bluetooth and plays one match there, with the heuristic bot at its own
/// seat. The controller writes the log of the test (E03-REQ-36) and keeps
/// the screen on while the phone has a role (E03-REQ-34).
///
/// The controller holds no widget. It calls its listeners after each
/// change of what the screen shows, also after each log line.
class LinkTestController extends ChangeNotifier {
  /// A link test on the radio behind [peripheral] and [central]. The
  /// player id comes from [storage]. [keepScreenOn] turns the wake lock of
  /// the phone on and off. The times of the log come from [clock], and
  /// every wait runs on a timer of [createTimer]: a test passes fake time.
  LinkTestController({
    required this._peripheral,
    required this._central,
    required this._storage,
    required this._keepScreenOn,
    this._clock = DateTime.now,
    this._createTimer = Timer.new,
  });

  /// The target points of the short match and of the long match.
  static const int shortMatch = 250;
  static const int longMatch = 5000;

  /// How long a bot waits before each move: the pause of the bot of the
  /// own seat and the bot pace of the bots of the host.
  static const Duration movePause = Duration(seconds: 1);

  /// How often "Reconnect 20 times" breaks the link (E03-REQ-38).
  static const int reconnectRounds = 20;

  /// A rejoin that takes longer has failed.
  static const Duration reconnectLimit = Duration(seconds: 60);

  /// How long and how often a host waits for a radio that does not know
  /// its state yet.
  static const Duration _statePause = Duration(milliseconds: 100);
  static const int _stateTries = 20;

  final BlePeripheralPort _peripheral;
  final BleCentralPort _central;
  final AppStorage _storage;
  final Future<void> Function(bool on) _keepScreenOn;
  final DateTime Function() _clock;
  final TimerFactory _createTimer;

  final List<String> _lines = [];
  bool _disposed = false;

  LinkTestRole _role = LinkTestRole.none;
  LinkTestProblem? _problem;

  /// Counts the starts and the ends of a role. A step that waited checks
  /// it: after another number the role of the step is over.
  int _run = 0;

  /// The wait of a host for the state of its radio.
  Timer? _pause;
  Completer<void>? _paused;

  TableHost? _host;
  TableFinder? _finder;
  TableJoiner? _joiner;
  BleJoinerLink? _joinerLink;
  MeasuringLink? _measuring;

  /// The session of the own seat and its bot, from the start of the match.
  GameSession? _session;
  SeatBot? _bot;
  bool _matchOver = false;

  /// A joiner: true while the link to the host is there, and after the
  /// host gave a seat.
  bool _linked = false;
  bool _wasLinked = false;
  bool _seated = false;

  /// A joiner: true from the end of a link until the table snapshot of the
  /// rejoin.
  bool _dropped = false;

  /// A joiner: the time of the tap on the table, and then of the end of
  /// the link that took the seat: the first one since the last rejoin.
  DateTime _since = DateTime(0);

  /// The round of "Reconnect 20 times" that runs, and its wait for the
  /// rejoin: true when the rejoin is there.
  int? _reconnectRound;
  Completer<bool>? _rejoin;

  /// What the phone does now.
  LinkTestRole get role => _role;

  /// Why the last role ended or did not start, or null. The next role
  /// starts with null.
  LinkTestProblem? get problem => _problem;

  /// The lines of the log, oldest first. Each line starts with its time of
  /// day. The log keeps its lines when a role ends.
  List<String> get log => UnmodifiableListView(_lines);

  /// The log with no line about a single table snapshot: those are most
  /// of the lines of a long match. While a role runs, the last line is the
  /// one about all snapshots so far, which the log gets at the end of the
  /// role.
  List<String> get shortLog => [
    for (final line in _lines)
      if (!_singleSnapshot.hasMatch(line)) line,
    if (_measuring?.summary case final summary?) _stamped(summary),
  ];

  /// A log line about one table snapshot, behind the time of the line.
  static final RegExp _singleSnapshot = RegExp(r'^\S+ snapshot \d');

  /// How many lines of a stack an uncaught error brings to the log.
  static const int _stackLines = 8;

  /// Writes [line] to the log: something that the screen has to say.
  void note(String line) => _log(line);

  /// Writes an error that no code caught to the log, with the top of
  /// [stack]: the log is the one thing that leaves a phone.
  void logError(Object error, StackTrace? stack) {
    _log('uncaught error: $error');
    if (stack == null) return;
    for (final frame in '$stack'.trimRight().split('\n').take(_stackLines)) {
      _log('  $frame');
    }
  }

  /// The tables nearby, while the phone looks for them (E03-REQ-32).
  List<FoundTable> get tables => _finder?.tables ?? const [];

  /// Who holds each seat of the table, or null with no table and before
  /// the host has seated a joiner.
  Seating? get seating => _host?.seating ?? _joiner?.seating;

  /// The seat of this phone, or null.
  int? get seat => _host?.seat ?? _joiner?.seat;

  /// A joiner: true while the link to the host is there.
  bool get linked => _linked;

  /// The table as the seat of this phone sees it, from the start of the
  /// match.
  SessionView? get view => _session?.view;

  /// True when "Start" starts the match: the phone hosts a table with a
  /// joiner, and the match has not started.
  bool get canStart {
    final host = _host;
    return host != null &&
        !host.started &&
        host.seating.emptySeats.length < seatCount - 1;
  }

  /// True when "Reconnect 20 times" starts a run: the phone is a joiner in
  /// a match with a link to the host, and no run goes on.
  bool get canReconnect =>
      _joiner != null &&
      _session != null &&
      _linked &&
      !_dropped &&
      _reconnectRound == null;

  /// The round of "Reconnect 20 times" that runs, from 1, or null.
  int? get reconnectRound => _reconnectRound;

  // -------------------------------------------------------------------------
  // The host

  /// "Host a table": opens a table with this phone at seat 0 and
  /// advertises it. A phone that cannot host gets its [problem] and a log
  /// line.
  Future<void> hostTable() async {
    if (_role != LinkTestRole.none) return;
    final run = await _begin(LinkTestRole.host);
    final player = await _player();
    if (run != _run) return;
    BleHostLink? link;
    LinkTestProblem? problem;
    // What a failure of the next call means.
    var atFailure = LinkTestProblem.noPermission;
    try {
      // An Android phone needs the permission to connect for its GATT
      // server too.
      await _central.requestPermissions();
      atFailure = LinkTestProblem.radioFailure;
      final state = await _hostingState(run);
      if (run != _run) return;
      switch (state) {
        case HostingState.bluetoothOff:
          _log('no table: Bluetooth is off');
          problem = LinkTestProblem.bluetoothOff;
        case HostingState.noPeripheralMode:
          _log('no table: this phone cannot advertise');
          problem = LinkTestProblem.noPeripheralMode;
        case HostingState.noPermission:
          // The start asks the player for the permission to advertise.
          atFailure = LinkTestProblem.noPermission;
        case HostingState.ready || HostingState.unknown:
          break;
      }
      if (problem == null) {
        link = BleHostLink(_peripheral, log: _log);
        await link.start(player.name);
      }
    } on Exception catch (error) {
      _log('no table: $error');
      problem = atFailure;
    }
    if (problem != null || run != _run) {
      await link?.close();
      if (run == _run) await _stop(problem);
      return;
    }
    _log('hosting the table "${player.name}"');
    final measuring = _measuring = MeasuringLink(
      link!,
      clock: _clock,
      log: _log,
    );
    _host = TableHost(
      link: measuring,
      playerId: player.id,
      playerName: player.name,
      clock: _clock,
      log: _log,
    )..addListener(_notify);
    _notify();
  }

  /// The hosting state of the radio. An iPhone makes its Bluetooth manager
  /// at the first call and knows the state a moment later, and the plugin
  /// has no event for it: the host asks again for a short time.
  Future<HostingState> _hostingState(int run) async {
    var state = await _peripheral.hostingState();
    for (
      var asked = 0;
      state == HostingState.unknown && asked < _stateTries && run == _run;
      asked++
    ) {
      final paused = _paused = Completer<void>();
      _pause = _createTimer(_statePause, paused.complete);
      await paused.future;
      if (run != _run) break;
      state = await _peripheral.hostingState();
    }
    return state;
  }

  /// "Start": starts the match of the table with [targetPoints]. A
  /// heuristic bot of the host plays each seat with no phone. Does nothing
  /// unless [canStart].
  void startMatch(int targetPoints) {
    final host = _host;
    if (host == null || !canStart) return;
    final seed = _clock().millisecondsSinceEpoch;
    _log('match to $targetPoints points, seed $seed');
    _play(
      host.start(
        setup: MatchSetup(seed: seed, targetPoints: targetPoints),
        bots: {
          for (final seat in host.seating.emptySeats)
            seat: BotSpec(
              botId: HeuristicBot.id,
              level: HeuristicBot.level,
              seed: seed * seatCount + seat,
            ),
        },
        botPace: movePause,
        createTimer: _createTimer,
      ),
    );
  }

  // -------------------------------------------------------------------------
  // The joiner

  /// "Join a table": looks for the tables nearby, see [tables]. A phone
  /// that cannot scan gets its [problem] and a log line.
  Future<void> findTables() async {
    if (_role != LinkTestRole.none) return;
    final run = await _begin(LinkTestRole.finder);
    if (run != _run) return;
    var atFailure = LinkTestProblem.noPermission;
    final finder = TableFinder(_central, onChange: _notify);
    try {
      await _central.requestPermissions();
      atFailure = LinkTestProblem.radioFailure;
      if (run != _run) return;
      _log('looking for tables');
      await finder.start();
    } on Exception catch (error) {
      _log('no scan: $error');
      if (run == _run) await _stop(atFailure);
      return;
    }
    if (run != _run) {
      await _stopFinder(finder);
      return;
    }
    _finder = finder;
    _notify();
  }

  /// Joins [table], one of [tables]: the phone connects, asks for a seat
  /// and keeps the link alive until [leave] (E03-REQ-33). Does nothing
  /// unless the phone looks for tables.
  Future<void> join(FoundTable table) async {
    final finder = _finder;
    if (_role != LinkTestRole.finder || finder == null) return;
    final run = _run;
    _finder = null;
    _role = LinkTestRole.joiner;
    _notify();
    await _stopFinder(finder);
    final player = await _player();
    if (run != _run) return;
    _log('joining "${table.name}" (${table.deviceId}) as "${player.name}"');
    _since = _clock();
    final link = _joinerLink = BleJoinerLink(
      _central,
      createTimer: _createTimer,
      log: _log,
    );
    final measuring = _measuring = MeasuringLink(
      link,
      clock: _clock,
      log: _log,
      onSnapshot: _onSnapshot,
    );
    _joiner = TableJoiner(
      link: measuring,
      playerId: player.id,
      playerName: player.name,
      createTimer: _createTimer,
      log: _log,
    )..addListener(_onJoiner);
    link.connect(table);
  }

  /// Something changed at the table joiner.
  void _onJoiner() {
    final joiner = _joiner;
    if (joiner == null) return;
    if (joiner.refusal case final reason?) {
      // A refused joiner keeps its link, and the link would ask again
      // after each refusal: the phone leaves.
      _log('the host refused this phone: ${reason.name}');
      unawaited(
        _stop(switch (reason) {
          RefuseReason.tableFull => LinkTestProblem.tableFull,
          RefuseReason.versionMismatch => LinkTestProblem.versionMismatch,
        }),
      );
      return;
    }
    // The table joiner has written the reason to the log.
    final failure = joiner.failure ?? joiner.session?.failure;
    if (failure != null) {
      unawaited(
        _stop(
          failure is TableClosed &&
                  failure.reason == TableClosedReason.endedByHost
              ? LinkTestProblem.tableEnded
              : LinkTestProblem.tableLost,
        ),
      );
      return;
    }
    if (joiner.connected != _linked) {
      _linked = joiner.connected;
      if (!_linked) {
        // A link that breaks again before the rejoin: the time counts
        // from the first break.
        if (!_dropped) _since = _clock();
        _dropped = true;
        _log('link to the host lost');
      } else {
        _log('link to the host ${_wasLinked ? 'back ' : ''}after ${_waited()}');
        _wasLinked = true;
        // Before the match the host gives a seat again, and no table
        // snapshot follows.
        if (joiner.session == null) _dropped = false;
      }
    }
    final seat = joiner.seat;
    if (!_seated && seat != null) {
      _seated = true;
      _log('seat $seat after ${_waited()}');
    }
    final session = joiner.session;
    if (_session == null && session != null) _play(session);
    _notify();
  }

  /// A table snapshot arrived at this joiner, and the table joiner has it.
  void _onSnapshot(int stateVersion) {
    if (!_dropped || !_linked) return;
    // The snapshot of the rejoin (E03-REQ-22).
    _dropped = false;
    _log(
      'rejoined after ${_waited()}: seat ${_joiner?.seat}, state version '
      '$stateVersion',
    );
    final rejoin = _rejoin;
    if (rejoin != null && !rejoin.isCompleted) rejoin.complete(true);
    _notify();
  }

  /// The time since [_since], for a log line.
  String _waited() => '${_clock().difference(_since).inMilliseconds} ms';

  /// "Reconnect 20 times" (E03-REQ-38): breaks the link on purpose, waits
  /// for the table snapshot of the rejoin and writes the time to the log,
  /// [reconnectRounds] times; then a line with the count that worked, the
  /// median and the slowest. A rejoin that is not there after
  /// [reconnectLimit] has failed and ends the run. Does nothing unless
  /// [canReconnect].
  Future<void> reconnect20Times() async {
    final link = _joinerLink;
    if (link == null || !canReconnect) return;
    final run = _run;
    final times = <Duration>[];
    for (var round = 1; round <= reconnectRounds; round++) {
      _reconnectRound = round;
      _notify();
      final rejoin = _rejoin = Completer<bool>();
      final start = _clock();
      final limit = _createTimer(reconnectLimit, () {
        if (!rejoin.isCompleted) rejoin.complete(false);
      });
      link.dropNow();
      final rejoined = await rejoin.future;
      limit.cancel();
      // The phone left the table.
      if (run != _run) return;
      if (!rejoined) {
        _log(
          'reconnect $round of $reconnectRounds: failed, no rejoin in '
          '${reconnectLimit.inSeconds} s',
        );
        break;
      }
      final time = _clock().difference(start);
      times.add(time);
      _log('reconnect $round of $reconnectRounds: ${time.inMilliseconds} ms');
    }
    _rejoin = null;
    _reconnectRound = null;
    _log(
      'reconnects: ${times.length} of $reconnectRounds worked'
      '${times.isEmpty ? '' : ', median ${median(times).inMilliseconds} ms, '
                'slowest ${times.reduce(_longer).inMilliseconds} ms'}',
    );
    _notify();
  }

  /// The median of [times], which is not empty: the middle one, or the
  /// mean of the 2 in the middle.
  static Duration median(List<Duration> times) {
    final sorted = [...times]..sort();
    final middle = sorted.length ~/ 2;
    return sorted.length.isOdd
        ? sorted[middle]
        : (sorted[middle - 1] + sorted[middle]) ~/ 2;
  }

  static Duration _longer(Duration a, Duration b) => a > b ? a : b;

  // -------------------------------------------------------------------------
  // Both roles

  /// "Leave": ends the role of the phone. A host closes its table, a
  /// joiner leaves its table, and the search for tables ends. The log
  /// stays.
  Future<void> leave() async {
    if (!_hasRole) return;
    _log('left the table');
    await _stop();
  }

  @override
  void dispose() {
    _disposed = true;
    if (_hasRole) unawaited(_stop());
    super.dispose();
  }

  /// True while the phone hosts, looks for tables or has joined one.
  bool get _hasRole =>
      _role != LinkTestRole.none && _role != LinkTestRole.leaving;

  /// Starts [role]: the screen stays on from here (E03-REQ-34). Returns
  /// the number of the run.
  Future<int> _begin(LinkTestRole role) async {
    final run = ++_run;
    _role = role;
    _problem = null;
    _notify();
    await _screen(true);
    return run;
  }

  /// Ends the role, with [problem] as the reason for the screen.
  Future<void> _stop([LinkTestProblem? problem]) async {
    _run++;
    if (_measuring?.summary case final summary?) _log(summary);
    final host = _host;
    final finder = _finder;
    final joiner = _joiner;
    _host = null;
    _finder = null;
    _joiner = null;
    _joinerLink = null;
    _measuring = null;
    _bot?.stop();
    _bot = null;
    _session?.removeListener(_onView);
    _session = null;
    _matchOver = false;
    _linked = false;
    _wasLinked = false;
    _seated = false;
    _dropped = false;
    _reconnectRound = null;
    final rejoin = _rejoin;
    _rejoin = null;
    if (rejoin != null && !rejoin.isCompleted) rejoin.complete(false);
    _pause?.cancel();
    _pause = null;
    final paused = _paused;
    _paused = null;
    if (paused != null && !paused.isCompleted) paused.complete();
    // The next role must not start before the radio and the wake lock of
    // this one are done: its start would come before their end.
    _role = LinkTestRole.leaving;
    _problem = problem;
    _notify();
    if (finder != null) await _stopFinder(finder);
    await joiner?.close();
    await host?.close();
    await _screen(false);
    _role = LinkTestRole.none;
    _notify();
  }

  Future<void> _stopFinder(TableFinder finder) async {
    try {
      await finder.stop();
    } on Exception catch (error) {
      _log('the scan did not stop: $error');
    }
  }

  /// Turns the wake lock on or off. A phone that cannot do it still runs
  /// the link test.
  Future<void> _screen(bool on) async {
    try {
      await _keepScreenOn(on);
    } on Exception catch (error) {
      _log('no wake lock: $error');
    }
  }

  /// The player of this phone: the stored player id, or a new one that the
  /// app stores, and the name of the link test.
  Future<({String id, String name})> _player() async {
    var id = await _storage.read(playerIdKey);
    // A stored value is input from outside the program.
    if (id == null || !_playerId.hasMatch(id)) {
      final random = Random.secure();
      id = [for (var i = 0; i < 16; i++) random.nextInt(16).toRadixString(16)]
          .join();
      await _storage.write(playerIdKey, id);
    }
    return (id: id, name: 'Phone ${id.substring(0, 4)}');
  }

  static final RegExp _playerId = RegExp(r'^[0-9a-f]{16}$');

  /// The match has started: the heuristic bot plays the seat of this phone
  /// through [session].
  void _play(GameSession session) {
    _session = session..addListener(_onView);
    _bot = SeatBot(session, createTimer: _createTimer, log: _log);
    _onView();
  }

  /// The session of the own seat has a new view, or it has failed.
  void _onView() {
    final session = _session;
    if (session == null) return;
    if (!_matchOver && session.view.view.phase == Phase.matchEnd) {
      _matchOver = true;
      final totals = session.view.view.totals;
      _log('match ended: ${totals[0]} : ${totals[1]}');
    }
    _notify();
  }

  void _log(String line) {
    _lines.add(_stamped(line));
    _notify();
  }

  /// [line] behind the time of now.
  String _stamped(String line) {
    final now = _clock();
    String digits(int value, int count) => '$value'.padLeft(count, '0');
    return '${digits(now.hour, 2)}:${digits(now.minute, 2)}:'
        '${digits(now.second, 2)}.${digits(now.millisecond, 3)} $line';
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }
}

/// Plays the seat of a game session with the heuristic bot, as a player
/// that taps: it waits [LinkTestController.movePause] before each move and
/// sends the move through the session, which is a proposal to the host at
/// a joiner (E03-REQ-35).
final class SeatBot {
  /// Plays the seat of [session] from now on until [stop]. The pause runs
  /// on a timer of [createTimer]. A move that the table rejects is a line
  /// for [log].
  SeatBot(this._session, {required this._createTimer, required this._log}) {
    _session.addListener(_plan);
    _plan();
  }

  final GameSession _session;
  final TimerFactory _createTimer;
  final void Function(String line) _log;
  final HeuristicBot _bot = HeuristicBot(
    const BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: 0),
  );

  /// The pause before the next move.
  Timer? _timer;

  /// True while a move has no answer.
  bool _sending = false;
  bool _stopped = false;

  /// True when the match waits for a move of the seat.
  bool get _mustAct => _session.failure == null && _session.view.mustAct;

  /// Ends the play: no move goes out any more.
  void stop() {
    _stopped = true;
    _timer?.cancel();
    _timer = null;
    _session.removeListener(_plan);
  }

  /// Starts the pause before the next move, when the seat must act and no
  /// move is on its way.
  void _plan() {
    if (_stopped || _timer != null || _sending || !_mustAct) return;
    _timer = _createTimer(LinkTestController.movePause, _move);
  }

  Future<void> _move() async {
    _timer = null;
    // The table can have gone on in the pause.
    if (!_mustAct) return;
    final move = _bot.choose(
      BotRequest(
        view: _session.view.view,
        mustAct: true,
        budget: Table.defaultBotBudget,
      ),
    )!;
    _sending = true;
    // The future has no end when the session fails: the bot then stays as
    // it is.
    final reason = await _session.send(move);
    _sending = false;
    // The table can have gone on while the move was on its way.
    if (reason != null) _log('move rejected: ${reason.name}');
    _plan();
  }
}
