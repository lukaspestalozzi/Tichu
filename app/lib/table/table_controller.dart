import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:tichu_bots/tichu_bots.dart' show BotSpec;
import 'package:tichu_engine/tichu_engine.dart'
    show MatchSetup, Phase, seatCount;
import 'package:tichu_table/tichu_table.dart';

import '../app_bots.dart';
import '../app_log.dart';
import '../ble/ble_host_link.dart';
import '../ble/ble_joiner_link.dart';
import '../ble/ble_ports.dart';
import '../ble/bluetooth_parts.dart';
import '../ble/table_finder.dart';
import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../match/match_table.dart';
import '../player.dart';
import '../solo.dart';
import '../storage.dart';
import 'rejoin.dart';

/// What a phone does on the way to a Bluetooth table and at it.
enum TableStage {
  /// It shows the tables nearby and offers "Create a table".
  looking,

  /// It opens its own table: the radio starts to advertise.
  opening,

  /// It connects to the table of another phone and waits for a seat.
  joining,

  /// It is at an open table, as the host or as a joiner: the seating
  /// shows.
  openTable,

  /// The match of the table runs or has ended: the game session is there.
  match,

  /// It leaves a table, and the radio still closes. Nothing starts until
  /// that is done.
  leaving,
}

/// Why the phone is back on the list of tables, or why the list does not
/// fill. The screen turns it into text.
enum TableProblem {
  /// Bluetooth is off.
  bluetoothOff,

  /// The app may not use Bluetooth.
  noPermission,

  /// The phone cannot be a Bluetooth peripheral: it can join tables only.
  noPeripheralMode,

  /// The radio did not do what the app asked for. The log has the reason.
  radioFailure,

  /// The host refused the phone: every seat is held.
  tableFull,

  /// The host refused the phone: the 2 phones run different versions of
  /// the app.
  versionMismatch,

  /// The host closed the table.
  tableClosed,

  /// The phone had no link to the host for too long, or it could not read
  /// what the host sent.
  tableLost,
}

/// The Bluetooth table of the players (E03-REQ-39 to E03-REQ-48): the
/// phone looks for the tables nearby, creates a table or joins one, shows
/// the seating of the open table, and holds the game session of its seat
/// once the match has started.
///
/// The controller is the one place of the app that holds the table host,
/// the table joiner and the Bluetooth links (AD-6): a screen reads the
/// getters here and gets a [GameSession] for the match screen. It holds no
/// widget, and it calls its listeners after each change of what a screen
/// shows.
///
/// A problem before the match (a refusal, a table that is closed or lost,
/// a radio that does not work) ends the table objects: the phone is back
/// on the list with its [problem]. A problem during the match is the
/// failure of [session], which the match screen shows.
///
/// The screen of the phone stays on from "Create a table" or the join
/// until the phone leaves the table (E03-REQ-34).
///
/// During the match the controller is the [MatchTable] of the match
/// screen. It also keeps the record for the rejoin offer of a joiner
/// (E03-REQ-51), see [RejoinRecord]: it stores the record when the game
/// session is there, and deletes it at the match result and at a table
/// that is closed or lost.
class TableController extends ChangeNotifier implements MatchTable {
  /// A controller on the radio and the wake lock of [parts] that does
  /// nothing until [open]. The player id and the player name come from
  /// [storage]. The host player chooses among [levels]: the bot levels of
  /// the app with the limits of the level screen. The times of the log
  /// come from [clock], and every wait runs on a timer of [createTimer]: a
  /// test passes fake time. The bots of a host are those of [botFactory]
  /// and move with [botPace]. The log lines go to [log].
  TableController({
    required BluetoothParts parts,
    required this._storage,
    List<BotLevel> levels = appBotLevels,
    this._clock = DateTime.now,
    this._createTimer = Timer.new,
    this._botFactory = createAppBot,
    this._botPace = LocalGameSession.defaultBotPace,
    void Function(String line)? log,
  }) : _peripheral = parts.peripheral,
       _central = parts.central,
       _keepScreenOn = parts.keepScreenOn,
       levels = List.unmodifiable(levels),
       _log = log ?? appLog.add {
    if (levels.isEmpty) {
      throw ArgumentError.value(levels, 'levels', 'must not be empty');
    }
  }

  /// How long and how often the phone waits for a radio that does not know
  /// its state yet.
  static const Duration _statePause = Duration(milliseconds: 100);
  static const int _stateTries = 20;

  final BlePeripheralPort _peripheral;
  final BleCentralPort _central;
  final Future<void> Function(bool on) _keepScreenOn;
  final AppStorage _storage;
  final DateTime Function() _clock;
  final TimerFactory _createTimer;
  final BotFactory _botFactory;
  final Duration _botPace;
  final void Function(String line) _log;

  /// The bot levels that the host player can choose for an empty seat,
  /// from the weakest to the strongest.
  @override
  final List<BotLevel> levels;

  bool _disposed = false;
  bool _closed = false;
  bool _ready = false;
  bool _screenOn = false;

  TableStage _stage = TableStage.looking;
  TableProblem? _problem;

  /// Counts the starts and the ends of a step. A step that waited checks
  /// it: after another number the step is over.
  int _run = 0;

  /// Completes when the radio of a "Create a table" in flight is done: its
  /// link has started, or it is closed again.
  Completer<void>? _opening;

  /// The wait for the state of the radio.
  Timer? _pause;
  Completer<void>? _paused;

  /// Listens to the state of Bluetooth of this phone, from [open] on.
  StreamSubscription<bool>? _radio;

  String _playerId = '';
  String? _name;

  TableFinder? _finder;
  TableHost? _host;
  TableJoiner? _joiner;
  GameSession? _session;

  /// The seed of the match of this host, from "Create a table" on.
  int _seed = 0;

  /// From "Create a table" to the open table: the time that the radio
  /// took to start (OKR-6).
  Duration _openingTook = Duration.zero;

  /// The name of the table that the phone joins.
  String _tableName = '';

  /// The table that the phone joins or has joined, as its record for the
  /// rejoin offer names it.
  RejoinRecord? _joined;

  /// True when [_joined] is the table that the phone looked for.
  bool _joinedSought = false;

  /// The steps with the stored record, one after the other: a delete never
  /// overtakes the store before it.
  Future<void> _recordSteps = Future.value();

  /// The table that the search looks for, or null: the phone joins it with
  /// no tap as soon as the list has it (E03-REQ-51). "Create a table", a
  /// join and the end of the visit end this search.
  RejoinRecord? get rejoinTarget => _rejoinTarget;
  RejoinRecord? _rejoinTarget;

  /// What the phone does now.
  TableStage get stage => _stage;

  /// Why the phone is on the list with no table, or why the list does not
  /// fill, or null. The next step of the player starts with null.
  TableProblem? get problem => _problem;

  /// True when the controller knows the player of this phone: [open] has
  /// read the storage. Before that no table is created or joined.
  bool get ready => _ready;

  /// The name of the player, or null when the app has to ask for it
  /// (E03-REQ-39).
  String? get name => _name;

  /// True while a scan for tables runs.
  bool get searching => _finder != null;

  /// True while the phone starts a search for tables: it asks for the
  /// permission and for the state of the radio. "Try again" has no place
  /// in that time.
  bool get startingSearch => _looks > 0;
  int _looks = 0;

  /// The tables nearby, while the phone looks for them (E03-REQ-42). The
  /// name of a table is the first 8 bytes of the name of its host player.
  List<FoundTable> get tables => _finder?.tables ?? const [];

  /// The name of the table that the phone joins, as the list had it.
  String get tableName => _tableName;

  /// True at the own table of this phone.
  @override
  bool get isHost => _host != null;

  /// Who holds each seat of the table, or null with no table and before
  /// the host has answered a joiner (E03-REQ-43).
  Seating? get seating => _host?.seating ?? _joiner?.seating;

  /// The seat of this phone. Null with no table, and for a player that
  /// waits for a seat at a table whose match runs.
  int? get seat => _host?.seat ?? _joiner?.seat;

  /// The target points of the match of the table, or null when the host
  /// names none (E03-REQ-40).
  int? get targetPoints => _host?.targetPoints ?? _joiner?.targetPoints;

  /// A joiner: true while the link to the host is there. A host: true.
  @override
  bool get linked => _host != null || (_joiner?.connected ?? false);

  /// The game session of the seat of this phone, from the start of the
  /// match on (E03-REQ-44). The match screen disposes it.
  GameSession? get session => _session;

  /// True when "Start match" starts the match: the phone hosts an open
  /// table with at least one joiner.
  bool get canStart {
    final host = _host;
    return host != null &&
        !host.started &&
        host.seating.emptySeats.length < seatCount - 1;
  }

  /// The bot specification that the host chose for the empty seat [seat],
  /// as the host sent it, or null: the seat has a player, or the host
  /// names no bot for it.
  BotSpec? botOf(int seat) => (_host?.bots ?? _joiner?.bots)?[seat];

  /// The bot level of the empty seat [seat], with the declared information
  /// and the limits of the bot specification of the host (INV-2,
  /// E03-REQ-46), or null, see [botOf]. A specification that names no
  /// level of this app gives a level with no line on how it plays.
  BotLevel? levelOf(int seat) {
    final spec = botOf(seat);
    if (spec == null) return null;
    // A bot specification of another phone is input from outside.
    final named = [...levels, ...appBotLevels];
    final known = named.any(
      (level) => level.level == spec.level && level.botId == spec.botId,
    );
    return known
        ? BotLevel.of(spec, named)
        : BotLevel(
            level: spec.level,
            botId: spec.botId,
            plays: _noLine,
            information: spec.information,
            deals: spec.playouts,
            budget: spec.budget,
          );
  }

  static String _noLine(AppLocalizations l10n) => '';

  // -------------------------------------------------------------------------
  // The player

  /// Reads the player of this phone from the storage and starts to look
  /// for the tables nearby. Called one time. With [rejoin] the search
  /// looks for that table and joins it, see [rejoinTarget].
  Future<void> open({RejoinRecord? rejoin}) async {
    _rejoinTarget = rejoin;
    final id = await playerId(_storage, log: _log);
    final name = await readPlayerName(_storage, log: _log);
    if (_closed) return;
    _playerId = id;
    _name ??= name;
    _ready = true;
    _radio = _central.radioOn.listen(_onRadio);
    await _look();
  }

  /// Takes [name] as the name of the player and stores it (E03-REQ-39).
  /// False, with no change, for a text that is no name, see
  /// [checkedPlayerName].
  bool setName(String name) {
    final checked = checkedPlayerName(name);
    if (checked == null) return false;
    _name = checked;
    _notify();
    // A phone that does not store the name asks again at its next start.
    storePlayerName(_storage, checked, log: _log).then<void>(
      (_) {},
      onError: (Object error) {
        _log('the name of the player is not stored: $error');
      },
    );
    return true;
  }

  // -------------------------------------------------------------------------
  // The tables nearby

  /// "Try again": starts the search for tables again. Does nothing unless
  /// the phone shows the list.
  Future<void> retry() async {
    if (_stage != TableStage.looking || !_ready || _closed) return;
    await _look();
  }

  /// Looks for the tables nearby, see [tables]. A phone that cannot scan
  /// gets its [problem] and a log line (E03-REQ-48). With [keep] the list
  /// shows that problem of the step before, unless the search has its own.
  Future<void> _look({TableProblem? keep}) async {
    _looks++;
    try {
      await _startSearch(keep);
    } finally {
      _looks--;
      _notify();
    }
  }

  Future<void> _startSearch(TableProblem? keep) async {
    final run = ++_run;
    final old = _finder;
    _finder = null;
    _stage = TableStage.looking;
    _problem = keep;
    _notify();
    if (old != null) await _stopFinder(old);
    if (run != _run) return;
    // What a failure of the next call means.
    var atFailure = TableProblem.noPermission;
    final finder = TableFinder(_central, onChange: _onTables);
    try {
      await _central.requestPermissions();
      if (run != _run) return;
      atFailure = TableProblem.radioFailure;
      // The central port has no call for the state of the radio.
      final state = await _hostingState(run);
      if (run != _run) return;
      if (state == HostingState.bluetoothOff) {
        _log('no search for tables: Bluetooth is off');
        _problem = TableProblem.bluetoothOff;
        _notify();
        return;
      }
      await finder.start();
    } on Exception catch (error) {
      _log('no search for tables: $error');
      if (run == _run) {
        _problem = atFailure;
        _notify();
      }
      return;
    }
    if (run != _run) {
      await _stopFinder(finder);
      return;
    }
    _finder = finder;
    _onTables();
  }

  /// The list of the tables has changed. The table of [rejoinTarget] is
  /// joined with no tap: the one with its Bluetooth id, else the one with
  /// its name.
  void _onTables() {
    _notify();
    final target = _rejoinTarget;
    if (target == null || _finder == null) return;
    FoundTable? found;
    for (final table in tables) {
      if (!target.isTable(table)) continue;
      found ??= table;
      if (table.deviceId == target.deviceId) found = table;
    }
    if (found != null) unawaited(join(found));
  }

  /// Bluetooth of this phone went off or on while the list shows
  /// (E03-REQ-48). At a table the link and the table objects deal with it.
  ///
  /// The radio also tells its state to each new listener, and "not on" is
  /// its word for a phone that may not use Bluetooth too. So the event
  /// counts only as a change: "off" ends a search that runs, and "on"
  /// starts one after "off". A search that starts reads the state itself.
  void _onRadio(bool on) {
    if (_stage != TableStage.looking || _closed || startingSearch) return;
    if (on) {
      if (_problem == TableProblem.bluetoothOff) unawaited(_look());
      return;
    }
    final finder = _finder;
    if (finder == null) return;
    _run++;
    _finder = null;
    _log('the search for tables ended: Bluetooth is off');
    _problem = TableProblem.bluetoothOff;
    _notify();
    unawaited(_stopFinder(finder));
  }

  /// The hosting state of the radio. An iPhone makes its Bluetooth manager
  /// at the first call and knows the state a moment later, and the plugin
  /// has no event for it: the phone asks again for a short time.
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

  // -------------------------------------------------------------------------
  // The host

  /// "Create a table": opens a table with the player at seat 0 and
  /// advertises it. Each seat gets the bot level "Rules" for the time when
  /// it is empty, and the table gets the target points of a solo match;
  /// the host player changes both at the open table. A phone that cannot
  /// host is back on the list with its [problem] (E03-REQ-48).
  ///
  /// Does nothing unless the phone shows the list and has the [name] of
  /// its player.
  Future<void> createTable() async {
    final name = _name;
    if (_stage != TableStage.looking || !_ready || _closed || name == null) {
      return;
    }
    final run = ++_run;
    final tapped = _clock();
    final finder = _finder;
    _finder = null;
    _rejoinTarget = null;
    _stage = TableStage.opening;
    _problem = null;
    _notify();
    final opening = _opening = Completer<void>();
    final BleHostLink? link;
    final TableProblem? problem;
    try {
      if (finder != null) await _stopFinder(finder);
      (link, problem) = run == _run
          ? await _startHostLink(run, name)
          : (null, null);
    } finally {
      _opening = null;
      opening.complete();
    }
    if (run != _run) return;
    if (link == null) {
      await _toList(problem);
      return;
    }
    final opened = _clock();
    _openingTook = opened.difference(tapped);
    final seed = _seed = opened.millisecondsSinceEpoch;
    final level = levels.firstWhere(
      (level) => level.level == defaultBotLevel.level,
      orElse: () => levels.first,
    );
    final host = TableHost(
      link: link,
      playerId: _playerId,
      playerName: name,
      clock: _clock,
      log: _log,
    );
    for (var seat = 0; seat < seatCount; seat++) {
      host.setBot(seat, level.spec(seed * seatCount + seat));
    }
    host
      ..setTargetPoints(soloTargetPoints)
      ..addListener(_notify);
    _host = host;
    _stage = TableStage.openTable;
    _notify();
  }

  /// The radio of a host: turns the wake lock on and starts to advertise
  /// the table of [name]. Gives the link, or the problem of a phone that
  /// cannot host, or neither when the step [run] is over: the player went
  /// back, and a link that started is closed again.
  Future<(BleHostLink?, TableProblem?)> _startHostLink(
    int run,
    String name,
  ) async {
    await _screen(true);
    if (run != _run) return (null, null);
    BleHostLink? link;
    TableProblem? problem;
    var atFailure = TableProblem.noPermission;
    // True when only the start can say whether the app may advertise.
    var asksAtStart = false;
    try {
      // An Android phone needs the permission to connect for its GATT
      // server too.
      await _central.requestPermissions();
      atFailure = TableProblem.radioFailure;
      final state = await _hostingState(run);
      if (run != _run) return (null, null);
      switch (state) {
        case HostingState.bluetoothOff:
          _log('no table: Bluetooth is off');
          problem = TableProblem.bluetoothOff;
        case HostingState.noPeripheralMode:
          _log('no table: this phone cannot advertise');
          problem = TableProblem.noPeripheralMode;
        case HostingState.noPermission:
          // The start asks the player for the permission to advertise.
          asksAtStart = true;
        case HostingState.ready || HostingState.unknown:
          break;
      }
      if (problem == null) {
        link = BleHostLink(_peripheral, log: _log);
        await link.start(name);
      }
    } on Exception catch (error) {
      _log('no table: $error');
      problem = atFailure;
      // A start that fails with the permission in place is a failure of
      // the radio: the radio knows the answer of the player now.
      if (asksAtStart &&
          await _peripheral.hostingState() == HostingState.noPermission) {
        problem = TableProblem.noPermission;
      }
    }
    if (problem != null || run != _run) {
      await link?.close();
      return (null, run == _run ? problem : null);
    }
    return (link, null);
  }

  /// The host player swaps the holders of the seats [a] and [b] of the
  /// open table (E03-REQ-06): every phone gets the new seating. Does
  /// nothing at a joiner and after the start.
  void swapSeats(int a, int b) {
    final host = _host;
    if (host == null || host.started) return;
    host.movePlayer(a, b);
  }

  /// The host player chooses [level] for the seat [seat] of the open table
  /// (E03-REQ-41): every phone shows it while the seat is empty, and the
  /// match seats that bot there. Does nothing at a joiner and after the
  /// start.
  void setLevel(int seat, BotLevel level) {
    final host = _host;
    if (host == null || host.started) return;
    host.setBot(seat, level.spec(_seed * seatCount + seat));
  }

  /// The host player chooses the target points of the match (E03-REQ-40).
  /// Does nothing at a joiner and after the start.
  void setTargetPoints(int points) {
    final host = _host;
    if (host == null || host.started) return;
    host.setTargetPoints(points);
  }

  /// "Start match": starts the match of the table with the chosen target
  /// points and, at each empty seat, the bot of the chosen level
  /// (E03-REQ-44). Does nothing unless [canStart].
  void startMatch() {
    final host = _host;
    if (host == null || !canStart) return;
    final setup = MatchSetup(seed: _seed, targetPoints: host.targetPoints!);
    final bots = host.bots;
    _log(
      'table match: seed ${setup.seed}, target ${setup.targetPoints}, '
      'bots $bots',
    );
    _session = host.start(
      setup: setup,
      bots: bots,
      botPace: _botPace,
      botFactory: _botFactory,
      createTimer: _createTimer,
    );
    _stage = TableStage.match;
    _notify();
  }

  // -------------------------------------------------------------------------
  // The joiner

  /// Joins [table], one of [tables] (E03-REQ-42): the phone connects, asks
  /// for a seat and keeps the link alive until it leaves (E03-REQ-33).
  ///
  /// Does nothing unless the phone looks for tables and has the [name] of
  /// its player.
  Future<void> join(FoundTable table) async {
    final finder = _finder;
    final name = _name;
    if (_stage != TableStage.looking ||
        !_ready ||
        _closed ||
        finder == null ||
        name == null) {
      return;
    }
    final run = ++_run;
    _finder = null;
    _stage = TableStage.joining;
    _problem = null;
    _tableName = table.name;
    // The table that the phone looks for: an advertisement can miss the
    // name that the record still has. Any other table has what the list has.
    final target = _rejoinTarget;
    final sought = target != null && target.isTable(table);
    final joined = RejoinRecord(
      deviceId: table.deviceId,
      name: sought && table.name.isEmpty ? target.name : table.name,
    );
    _joined = joined;
    _joinedSought = sought;
    _rejoinTarget = null;
    _notify();
    await _stopFinder(finder);
    if (run != _run) return;
    await _screen(true);
    if (run != _run) return;
    _log('joining the table "${table.name}" (${table.deviceId})');
    final link = BleJoinerLink(_central, createTimer: _createTimer, log: _log);
    _joiner = TableJoiner(
      link: link,
      playerId: _playerId,
      playerName: name,
      createTimer: _createTimer,
      log: _log,
    )..addListener(_onJoiner);
    // The link finds a host with a new address by the name of its table.
    link.connect((deviceId: joined.deviceId, name: joined.name));
  }

  /// Something changed at the table joiner.
  void _onJoiner() {
    final joiner = _joiner;
    if (joiner == null) return;
    // During the match the session says what happened to the table.
    if (_session != null) {
      _notify();
      return;
    }
    if (joiner.refusal case final reason?) {
      // E03-REQ-47. A refused joiner keeps its link, and the link would
      // ask again after each refusal: the phone leaves.
      _log('the host refused this phone: ${reason.name}');
      // Every seat is held: the match of the record is over. Another
      // version of the app says nothing about the match.
      if (reason == RefuseReason.tableFull) _forgetJoined();
      unawaited(
        _toList(switch (reason) {
          RefuseReason.tableFull => TableProblem.tableFull,
          RefuseReason.versionMismatch => TableProblem.versionMismatch,
        }),
      );
      return;
    }
    // The table joiner has written the reason to the log.
    if (joiner.failure case final failure?) {
      if (failure is TableClosed) _forgetJoined();
      unawaited(
        _toList(
          failure is TableClosed &&
                  failure.reason == TableClosedReason.endedByHost
              ? TableProblem.tableClosed
              : TableProblem.tableLost,
        ),
      );
      return;
    }
    if (joiner.session case final session?) {
      _session = session;
      _stage = TableStage.match;
      final record = _joined!;
      _recordStep((storage) => storeRejoin(storage, record));
      session.addListener(_onJoinerSession);
      // A phone that comes back can get the match result at once.
      _onJoinerSession();
    } else if (_stage == TableStage.joining && joiner.seating != null) {
      _stage = TableStage.openTable;
    }
    _notify();
  }

  /// The session of a joiner has a new view or a failure: the record for
  /// the rejoin offer goes when no match is left to come back to. A leave
  /// and an app that stops leave it in the storage (E03-REQ-51).
  void _onJoinerSession() {
    final session = _session;
    if (session == null) return;
    if (session.view.view.phase != Phase.matchEnd &&
        session.failure is! TableClosed) {
      return;
    }
    session.removeListener(_onJoinerSession);
    _recordStep(deleteRejoin);
  }

  /// The table that the phone tried to join is closed or full: a record of
  /// that table has no use any more. It is the table of the record when the
  /// phone looked for it, or when it has the Bluetooth id of the record. The
  /// record of another table stays, also of one with the same name.
  void _forgetJoined() {
    final joined = _joined;
    if (joined == null) return;
    final sought = _joinedSought;
    _recordStep((storage) async {
      final record = await readRejoin(storage, log: _log);
      if (record == null) return;
      if (sought || record.deviceId == joined.deviceId) {
        await deleteRejoin(storage);
      }
    });
  }

  /// Does [step] with the stored record after the steps before it. A
  /// storage that fails costs the offer only: the match goes on.
  void _recordStep(Future<void> Function(AppStorage storage) step) {
    _recordSteps = _recordSteps
        .then((_) => step(_storage))
        .then<void>(
          (_) {},
          onError: (Object error) {
            _log('the record for the rejoin offer is not changed: $error');
          },
        );
  }

  // -------------------------------------------------------------------------
  // The table of the match screen

  @override
  List<TablePlayer> get waitingPlayers => _host?.waitingPlayers ?? const [];

  @override
  int get drops => _host?.drops ?? 0;

  @override
  int get rejoins => _host?.rejoins ?? 0;

  /// The host counts from its open table, and the player from the tap on
  /// "Create a table": the start of the radio is part of the time.
  @override
  Duration? get seatedAfter => switch (_host?.seatedAfter) {
    null => null,
    final time => time + _openingTook,
  };

  @override
  void seatStandIn(int seat, BotLevel level) {
    // The player can come back between the sheet and the tap.
    final host = _host;
    if (host == null || !_running(host) || !_isSeat(seat)) return;
    final holder = host.snapshot!.holders[seat];
    if (holder is! HumanHolder || !holder.waiting) return;
    host.seatStandIn(seat, level.spec(_seed * seatCount + seat));
  }

  @override
  void seatWaitingPlayer(String playerId, int seat) {
    // The next round can start, and the player can go, between the sheet
    // and the tap.
    final host = _host;
    if (host == null || !_running(host) || !_isSeat(seat)) return;
    final snapshot = host.snapshot!;
    if (snapshot.state.phase != Phase.roundEnd) return;
    final holder = snapshot.holders[seat];
    if (holder is! BotHolder || holder.standInFor != null) return;
    if (!host.waitingPlayers.any((player) => player.id == playerId)) return;
    host.seatWaitingPlayer(playerId, seat);
  }

  static bool _running(TableHost host) => host.session?.running ?? false;

  static bool _isSeat(int seat) => seat >= 0 && seat < seatCount;

  // -------------------------------------------------------------------------
  // Both roles

  /// "Leave" and "Back": the phone leaves its table, or gives up the
  /// attempt to open or join one, and shows the list again. A host closes
  /// its table for every phone. Does nothing on the list.
  Future<void> leaveTable() async {
    if (_closed ||
        _stage == TableStage.looking ||
        _stage == TableStage.leaving) {
      return;
    }
    _log('left the table');
    await _toList();
  }

  /// The end of the visit: the phone leaves its table and ends its search.
  /// A host closes its table for every phone. Nothing starts after it. A
  /// second call does nothing.
  Future<void> close() async {
    if (_closed) return;
    _closed = true;
    final radio = _radio;
    _radio = null;
    await radio?.cancel();
    await _stop();
  }

  @override
  void dispose() {
    _disposed = true;
    unawaited(close());
    super.dispose();
  }

  /// Ends the table objects with [problem] as the reason for the screen,
  /// and looks for tables again.
  Future<void> _toList([TableProblem? problem]) async {
    await _stop(problem);
    if (_closed) return;
    await _look(keep: problem);
  }

  /// Ends the search and the table of the phone, in the order in which
  /// the radio needs it.
  Future<void> _stop([TableProblem? problem]) async {
    _run++;
    final finder = _finder;
    final joiner = _joiner;
    final host = _host;
    _finder = null;
    _joiner = null;
    _host = null;
    _session?.removeListener(_onJoinerSession);
    _session = null;
    _tableName = '';
    _joined = null;
    _joinedSought = false;
    _rejoinTarget = null;
    _pause?.cancel();
    _pause = null;
    final paused = _paused;
    _paused = null;
    if (paused != null && !paused.isCompleted) paused.complete();
    // The next step must not start before the radio and the wake lock of
    // this one are done: its start would come before their end.
    _stage = TableStage.leaving;
    _problem = problem;
    _notify();
    // A start to advertise that is on its way ends first: its end would
    // stop the radio of the next table.
    await _opening?.future;
    if (finder != null) await _stopFinder(finder);
    await joiner?.close();
    await host?.close();
    await _screen(false);
  }

  Future<void> _stopFinder(TableFinder finder) async {
    try {
      await finder.stop();
    } on Exception catch (error) {
      _log('the scan did not stop: $error');
    }
  }

  /// Turns the wake lock on or off (E03-REQ-34). A phone that cannot do it
  /// still plays.
  Future<void> _screen(bool on) async {
    if (_screenOn == on) return;
    _screenOn = on;
    try {
      await _keepScreenOn(on);
    } on Exception catch (error) {
      _log('no wake lock: $error');
    }
  }

  void _notify() {
    if (!_disposed) notifyListeners();
  }
}
