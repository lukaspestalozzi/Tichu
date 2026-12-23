import 'dart:async';

import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';

import 'game_session.dart';
import 'link.dart';
import 'seat_driver.dart';
import 'table.dart';
import 'table_host.dart';
import 'table_joiner.dart';

/// Builds a bot from its specification. The simulation uses [createBot]; a
/// test passes its own function.
typedef BotFactory = Bot Function(BotSpec spec);

/// Exit code of [simulate] when no match failed.
const int exitOk = 0;

/// Exit code of [simulate] when at least one match failed, or when the
/// win rate of team A is below `--min-win-rate`.
const int exitFailed = 1;

/// Exit code of [simulate] for bad arguments (`EX_USAGE`).
const int exitUsage = 64;

/// A simulated match that is longer than this many rounds is failed.
const int defaultMaxRounds = 500;

/// A match of a table of game sessions is failed when it has no new state
/// version for this time: 3 times the time limit of a bot.
const Duration defaultStallLimit = Duration(seconds: _stallSeconds);
const int _stallSeconds = 30;

/// The usage text of the simulation runner.
const String simulationUsage =
    '''
Usage: dart run tichu_table:simulate [--matches <n>] [--seed <n>] [--target <n>]
           [--team-a <bot>] [--team-b <bot>] [--min-win-rate <percent>]
           [--joiners <n>]

Plays matches of 4 bots with no user interface and counts the matches that
finish (OKR-1). With no team option the 4 bots are random bots. With a team
option the runner compares 2 bots (OKR-2): each team has one bot in both of
its seats, and each match seed is played 2 times with the teams in swapped
seats. With --joiners the runner plays each match at a table of several
game sessions over the in-memory link (E03-REQ-18).

  --matches <n>  Number of matches, 1 or more. Default: 1000. With a team
                 option the number must be even.
  --seed <n>     Seed of the first match. Match i has the seed <n> + i, and
                 the bot of seat s has the seed (<n> + i) * 4 + s. Default: 1.
                 With a team option match i has the seed <n> + i / 2, rounded
                 down: team A sits in the seats 0 and 2 in the first match of
                 a seed and in the seats 1 and 3 in the second one.
  --target <n>   Target points of a match, 1 or more. Default: 1000.
  --team-a <bot> The bot of team A: $_botIdList. Default: random.
                 The search bot also takes the form ${SearchBot.id}:<count> with its
                 playout count, 1 or more: the number of card distributions
                 that the bot deals for one request. It plays each of its
                 candidate moves one time on each of them. With no count it
                 uses ${SearchBot.defaultPlayouts}.
  --team-b <bot> The bot of team B, in the same form. Default: random.
  --min-win-rate <percent>
                 The gate: the run fails when team A wins less than this
                 share of the finished matches, from 0 to 100. Needs a team
                 option.
  --joiners <n>  Plays each match at a table of one host player in seat 0
                 and <n> joiners, 1 to 3, in the seats 1 to <n>, over the
                 in-memory link, with a random bot in each other seat. The
                 player of a seat sends a random legal move when the seat
                 must act; the player of seat s has the seed of the bot of
                 seat s. The runner compares the game sessions after each
                 move. Takes no team option.
  --help         Prints this text.

A match is failed on an exception, on a bot fault, or when it is longer than
$defaultMaxRounds rounds. A failed match counts for no team. A match of a table is also
failed when 2 game sessions differ after a move, and when the table gets no
move for $_stallSeconds s.

With a team option the last line names the bot and the wins of each team and
the win rate of team A over the finished matches.

Exit code: 0 when no match failed and the gate holds, 1 when a match failed
or the win rate is below the gate, 64 for bad arguments.''';

/// The bot ids that a team option takes, for the usage text.
const String _botIdList =
    '${RandomBot.id}, ${HeuristicBot.id}, ${SearchBot.id}';

/// The simulation runner: plays matches of 4 bots on a [Table] with no user
/// interface (INV-5) and returns the exit code.
///
/// [arguments] are the command-line arguments, see [simulationUsage]. With
/// no team option the runner seats 4 random bots and plays one match for
/// each seed. With `--team-a` or `--team-b` it seats one bot for each team
/// and plays each match seed 2 times, with the teams in swapped seats.
///
/// The runner writes one line for each match to [out], then one line for
/// each failed match with its seed and its bot specifications (AD-3), then
/// the line `finished N, failed M`. With a team option one more line gives
/// the wins of each team and the win rate of team A, and a line of the gate
/// follows when `--min-win-rate` is given and the run does not pass. The
/// stack trace of an exception goes to [err], which defaults to [out]. The
/// output holds no time, so the same arguments give the same output.
///
/// With `--joiners` each match runs at a table of one host player and
/// joiners over a [MemoryLink], see [simulationUsage]: the runner fails the
/// match when a game session does not show the state version and the seat
/// view of the snapshot of the host (INV-4). [joinerLink] gets the link end
/// of each joiner and returns the end that the joiner uses; a test passes
/// an end that loses or changes messages. Such a match is also failed when
/// it has no new state version for [stallLimit]: a table that waits for a
/// move that never comes must not end the run with no word.
///
/// [botFactory] builds the bots; a match is failed when it runs longer than
/// [maxRounds] rounds.
Future<int> simulate(
  List<String> arguments, {
  required StringSink out,
  StringSink? err,
  BotFactory botFactory = createBot,
  int maxRounds = defaultMaxRounds,
  Link Function(Link link)? joinerLink,
  Duration stallLimit = defaultStallLimit,
}) async {
  err ??= out;
  final _Options options;
  try {
    options = _Options.parse(arguments);
  } on FormatException catch (problem) {
    err
      ..writeln(problem.message)
      ..writeln()
      ..writeln(simulationUsage);
    return exitUsage;
  }
  if (options.help) {
    out.writeln(simulationUsage);
    return exitOk;
  }

  final teams = options.teams;
  final failures = <String>[];
  // The wins of team A and of team B.
  final wins = [0, 0];
  for (var match = 0; match < options.matches; match++) {
    // With teams each seed is played 2 times. Team A sits in the seats 0
    // and 2 the first time and in the seats 1 and 3 the second time.
    final matchSeed = options.seed + (teams == null ? match : match ~/ 2);
    final teamOfA = teams == null ? 0 : match % 2;
    final where = teams == null
        ? ''
        : ' (A in ${teamOfA == 0 ? '0+2' : '1+3'})';
    final specs = [
      for (var seat = 0; seat < seatCount; seat++)
        (teams == null ? _TeamBot.random : teams[teamOf(seat) ^ teamOfA]).spec(
          matchSeed * 4 + seat,
        ),
    ];
    final setup = MatchSetup(seed: matchSeed, targetPoints: options.target);
    final joiners = options.joiners;
    if (joiners != null) {
      // A table of game sessions: the seats 0 to [joiners] are humans.
      final table = _TableMatch(
        setup: setup,
        joiners: joiners,
        specs: specs,
        botFactory: botFactory,
        maxRounds: maxRounds,
        joinerLink: joinerLink,
        stallLimit: stallLimit,
      );
      final state = await table.play();
      final failure = table.failure;
      if (table.exception case (final error, final stackTrace)?) {
        err
          ..writeln('match $match seed $matchSeed: $error')
          ..writeln(stackTrace);
      }
      if (failure == null) {
        final totals = state.totals;
        out.writeln(
          'match $match seed $matchSeed: ${totals[0]}:${totals[1]} '
          'in ${_roundsOf(state)} rounds',
        );
      } else {
        out.writeln('match $match seed $matchSeed: failed, $failure');
        failures.add(
          'failed seed $matchSeed: '
          '${[joiners == 1 ? '1 joiner' : '$joiners joiners', ...specs.skip(joiners + 1)].join(', ')}',
        );
      }
      continue;
    }
    String? failure;
    MatchReport? report;
    try {
      report = await runMatch(
        setup: setup,
        drivers: [for (final spec in specs) BotDriver(botFactory(spec))],
        maxRounds: maxRounds,
      );
      if (report.faults.isNotEmpty) {
        failure =
            '${report.faults.length} bot faults, the first: '
            '${report.faults.first}';
      } else if (!report.finished) {
        failure = 'more than $maxRounds rounds';
      }
    } catch (error, stackTrace) {
      // An exception is a bug (of a bot, the table or the engine). The
      // runner records the match as failed and plays the next one.
      failure = 'exception: $error';
      err
        ..writeln('match $match seed $matchSeed$where: $error')
        ..writeln(stackTrace);
    }
    if (failure == null) {
      final state = report!.state;
      final totals = state.totals;
      wins[state.winningTeam! ^ teamOfA]++;
      out.writeln(
        'match $match seed $matchSeed$where: ${totals[0]}:${totals[1]} '
        'in ${report.rounds} rounds',
      );
    } else {
      out.writeln('match $match seed $matchSeed$where: failed, $failure');
      failures.add('failed seed $matchSeed$where: ${specs.join(', ')}');
    }
  }
  failures.forEach(out.writeln);
  final finished = options.matches - failures.length;
  out.writeln('finished $finished, failed ${failures.length}');
  if (teams == null) return failures.isEmpty ? exitOk : exitFailed;

  // A failed match counts for no team.
  final rate = finished == 0 ? 0.0 : wins[0] * 100 / finished;
  out.writeln(
    'team A (${teams[0].text}) won ${wins[0]}, '
    'team B (${teams[1].text}) won ${wins[1]}, '
    'win rate of team A: ${rate.toStringAsFixed(1)} %',
  );
  final minWinRate = options.minWinRate;
  if (minWinRate != null) {
    if (failures.isNotEmpty) {
      out.writeln('gate failed: ${failures.length} failed matches');
    } else if (wins[0] * 100 < minWinRate * finished) {
      out.writeln(
        'gate failed: the win rate of team A is below '
        '${_percent(minWinRate)} %',
      );
      return exitFailed;
    }
  }
  return failures.isEmpty ? exitOk : exitFailed;
}

/// The number of rounds that were scored up to [state].
int _roundsOf(GameState state) => MatchReport(
  state: state,
  faults: const [],
  longestBotMove: const [],
).rounds;

/// One match at a table of one host player and joiners over a
/// [MemoryLink] (E03-REQ-18): the game sessions of all phones in one
/// process.
///
/// The host player holds seat 0 and the joiners the seats 1 to [joiners];
/// a bot holds each other seat. The player of a seat sends the move of a
/// random bot when the seat must act, and makes no optional move: the
/// order of the proposals then does not depend on a timer.
///
/// The match is failed when a game session does not show what the host
/// has (INV-4):
///
/// - Each view that a session publishes must be the seat view of the
///   snapshot of the host with that state version, and it must be the next
///   state version.
/// - When the link is idle, every session must show the newest snapshot of
///   the host.
///
/// The match is also failed when it has no new state version for
/// [stallLimit]: the table waits for a move that does not come. The timer
/// of this check is the one thing of the match that reads a clock; it
/// changes nothing in a match that goes on.
final class _TableMatch {
  _TableMatch({
    required this.setup,
    required this.joiners,
    required this.specs,
    required this.botFactory,
    required this.maxRounds,
    required this.joinerLink,
    required this.stallLimit,
  });

  final MatchSetup setup;
  final int joiners;

  /// The bot specification of each seat. A human seat plays the moves of
  /// the random bot of its entry.
  final List<BotSpec> specs;
  final BotFactory botFactory;
  final int maxRounds;
  final Link Function(Link link)? joinerLink;
  final Duration stallLimit;

  /// Why the match is failed, or null.
  String? failure;

  /// The exception that failed the match, if one did.
  (Object, StackTrace)? exception;

  final Completer<GameState> _result = Completer();
  late final MemoryLink _link = MemoryLink(onIdle: _onIdle);
  TableHost? _host;
  Timer? _stallTimer;

  /// The number of snapshots of the host at the last look of the stall
  /// timer.
  int _snapshotsAtLastLook = -1;
  final List<TableJoiner> _joiners = [];
  final List<GameSession> _sessions = [];

  /// The snapshot of the host for each state version.
  final List<TableSnapshot> _snapshots = [];

  /// The log lines of the bot faults.
  final List<String> _faults = [];

  /// The last game state of a match whose table has returned.
  GameState? _last;
  bool _started = false;
  bool _over = false;

  /// Plays the match and returns its last game state. [failure] says
  /// whether the match is failed.
  Future<GameState> play() {
    // An exception in a listener of the link or of a session has no
    // caller: the zone takes it, and the match is failed.
    runZonedGuarded(_open, _onError);
    return _result.future;
  }

  void _open() {
    _stallTimer = Timer.periodic(stallLimit, (_) {
      if (_snapshots.length != _snapshotsAtLastLook) {
        _snapshotsAtLastLook = _snapshots.length;
        return;
      }
      _fail(
        _snapshots.isEmpty
            ? 'the match did not start'
            : 'no new state version after the state version '
                  '${_snapshots.last.stateVersion}: the table waits for the '
                  'seats ${seatsToAct(_snapshots.last.state).join(', ')}',
      );
    });
    _host = TableHost(
      link: _link,
      playerId: 'player 0',
      playerName: 'Player 0',
      log: _onLog,
    );
    for (var i = 1; i <= joiners; i++) {
      final end = _link.join('phone $i');
      final joiner = TableJoiner(
        link: joinerLink?.call(end) ?? end,
        playerId: 'player $i',
        playerName: 'Player $i',
        log: _onLog,
      );
      _joiners.add(joiner);
      joiner.addListener(() => _onJoiner(joiner));
    }
    // The hellos are on their way. The match starts when the link is idle.
  }

  void _start() {
    _started = true;
    final host = _host!;
    final seated = seatCount - host.seating.emptySeats.length;
    if (seated != joiners + 1) {
      _fail('${seated - 1} of $joiners joiners have a seat');
      return;
    }
    final session = host.start(
      setup: setup,
      bots: {
        for (var seat = joiners + 1; seat < seatCount; seat++)
          seat: specs[seat],
      },
      botPace: Duration.zero,
      botFactory: botFactory,
      onSnapshot: _onHostSnapshot,
    );
    _watch(session);
    session.done.then((state) {
      if (_over) return;
      // The joiners have the last snapshot when the link is idle.
      _last = state;
      if (_link.isIdle) _onIdle();
    }, onError: _onError);
  }

  void _onHostSnapshot(TableSnapshot snapshot) {
    if (_over) return;
    _snapshots.add(snapshot);
    if (snapshot.state.roundIndex >= maxRounds) {
      _fail('more than $maxRounds rounds');
    }
  }

  void _onJoiner(TableJoiner joiner) {
    if (_over) return;
    if (joiner.refusal case final reason?) {
      _fail('the host refused a joiner: ${reason.name}');
    } else if (joiner.failure case final problem?) {
      _fail('a joiner has lost the table: ${_oneLine(problem)}');
    } else if (joiner.session case final session?
        when !_sessions.contains(session)) {
      _watch(session);
    }
  }

  /// Checks each view of [session] and plays its seat.
  void _watch(GameSession session) {
    final seat = session.seat;
    _sessions.add(session);
    var next = 0;
    void check() {
      if (_over) return;
      if (session.failure case final problem?) {
        // The error of the table of the host comes with its stack trace
        // from `done`.
        if (session is RemoteGameSession) {
          _fail('seat $seat has lost the table: ${_oneLine(problem)}');
        }
        return;
      }
      final view = session.view;
      final version = view.stateVersion;
      if (version != next) {
        _fail(
          'seat $seat shows the state version $version, and its next one '
          'is the state version $next',
        );
      } else if (version >= _snapshots.length ||
          !_shows(view, _snapshots[version])) {
        _fail(
          'seat $seat does not show the snapshot of the host with the '
          'state version $version',
        );
      }
      next = version + 1;
    }

    check();
    session.addListener(check);
    _SeatPlayer(session, RandomBot(specs[seat]), _onError, () => _over);
  }

  /// No message is on its way.
  void _onIdle() {
    if (_over) return;
    if (!_started) {
      _start();
      return;
    }
    // Every phone has the newest snapshot of the host.
    final newest = _snapshots.last;
    if (_sessions.length != joiners + 1) {
      _fail('${_sessions.length - 1} of $joiners joiners have a session');
      return;
    }
    for (final session in _sessions) {
      if (!_shows(session.view, newest)) {
        _fail(
          'seat ${session.seat} shows the state version '
          '${session.view.stateVersion}, and the host has the state '
          'version ${newest.stateVersion}',
        );
        return;
      }
    }
    final last = _last;
    if (last == null) return;
    if (_faults.isNotEmpty) {
      _fail('${_faults.length} bot faults, the first: ${_faults.first}');
    } else if (last.phase != Phase.matchEnd) {
      _fail('the table stopped in the phase ${last.phase.name}');
    } else {
      unawaited(_finish(last));
    }
  }

  /// True when [view] is the view of its seat on [snapshot].
  static bool _shows(SessionView view, TableSnapshot snapshot) {
    if (view.stateVersion != snapshot.stateVersion ||
        view.view != viewFor(snapshot.state, view.seat)) {
      return false;
    }
    for (var seat = 0; seat < seatCount; seat++) {
      if (view.holders[seat] != snapshot.holders[seat]) return false;
    }
    return true;
  }

  /// The text of [problem] for the line of a failed match. A
  /// [FormatException] prints its input on more lines.
  static String _oneLine(Object problem) =>
      problem is FormatException ? problem.message : '$problem';

  void _onLog(String line) {
    const fault = 'bot fault: ';
    if (line.startsWith(fault)) _faults.add(line.substring(fault.length));
  }

  void _onError(Object error, StackTrace stackTrace) {
    exception ??= (error, stackTrace);
    if (_over) {
      // The match has its last game state, and the phones leave. An
      // exception there still fails the match.
      failure ??= 'exception after the end of the match: $error';
      return;
    }
    _fail('exception: $error');
  }

  void _fail(String why) {
    if (_over) return;
    failure = why;
    unawaited(
      _finish(_snapshots.isEmpty ? newGame(setup) : _snapshots.last.state),
    );
  }

  /// Ends the match: the table closes, and every phone leaves. The match
  /// has its result when all of them have left, so that an exception of
  /// the leaving is in [failure].
  Future<void> _finish(GameState state) async {
    _over = true;
    _stallTimer?.cancel();
    try {
      await Future.wait([
        if (_host case final host?) host.close(),
        for (final joiner in _joiners) joiner.close(),
      ]);
    } catch (error, stackTrace) {
      _onError(error, stackTrace);
    }
    _result.complete(state);
  }
}

/// The player of one human seat of a [_TableMatch]: it sends the move of
/// [brain] for each view in which the match waits for the seat. A rejected
/// move is no fault: another seat can change the table before the move
/// arrives. The player then moves again.
final class _SeatPlayer {
  _SeatPlayer(this.session, this.brain, this.onError, this.matchOver) {
    session.addListener(_act);
    _act();
  }

  final GameSession session;
  final Bot brain;
  final void Function(Object error, StackTrace stackTrace) onError;

  /// True when the match has ended: its sessions take no more moves.
  final bool Function() matchOver;
  bool _busy = false;

  Future<void> _act() async {
    if (_busy ||
        matchOver() ||
        !session.view.mustAct ||
        session.failure != null) {
      return;
    }
    _busy = true;
    try {
      final move = await brain.chooseMove(
        BotRequest(
          view: session.view.view,
          mustAct: true,
          budget: Table.defaultBotBudget,
        ),
      );
      // The match can end while the brain thinks.
      if (matchOver()) return;
      await session.send(move!);
    } catch (error, stackTrace) {
      onError(error, stackTrace);
      return;
    }
    _busy = false;
    unawaited(_act());
  }
}

/// [value] with no decimal places when it has none, for example `55`.
String _percent(double value) =>
    value == value.truncateToDouble() ? '${value.truncate()}' : '$value';

/// The bot of one team: the value of `--team-a` or `--team-b`.
final class _TeamBot {
  const _TeamBot._(this.text, this.botId, this.level, [this.playouts]);

  /// Reads the value [text] of the option `--[option]`: a bot id, or
  /// `search:<count>` for the search bot with a playout count. This is the
  /// one place that knows the form of the value.
  ///
  /// The search bot with no count gets [SearchBot.defaultPlayouts]: every
  /// search bot of a simulation has a count and so reads no clock (AD-3).
  /// A specification with no count would search by time.
  ///
  /// Throws a [FormatException] for a bot id that no bot has, for a count
  /// that is no whole number of 1 or more, and for a count behind a bot
  /// that takes none.
  factory _TeamBot.parse(String text, String option) {
    final colon = text.indexOf(':');
    final botId = colon < 0 ? text : text.substring(0, colon);
    final level = botLevels[botId];
    if (level == null) {
      throw FormatException(
        'Unknown bot "$text" (--$option). The bots are: $_botIdList.',
      );
    }
    if (colon < 0) {
      return _TeamBot._(
        text,
        botId,
        level,
        botId == SearchBot.id ? SearchBot.defaultPlayouts : null,
      );
    }
    if (botId != SearchBot.id) {
      throw FormatException(
        'The bot "$botId" takes no playout count: "$text" (--$option). '
        'Only ${SearchBot.id}:<count> has one.',
      );
    }
    final count = text.substring(colon + 1);
    // Digits only: no sign, no space, no other number form.
    final playouts = _digits.hasMatch(count) ? int.tryParse(count) : null;
    if (playouts == null || playouts < 1) {
      throw FormatException(
        '"$count" is no playout count, a whole number of 1 or more: '
        '"$text" (--$option).',
      );
    }
    return _TeamBot._(text, botId, level, playouts);
  }

  static final RegExp _digits = RegExp(r'^[0-9]{1,9}$');

  /// The bot of every seat with no team option, and of a team with no
  /// option of its own.
  static const _TeamBot random = _TeamBot._(
    RandomBot.id,
    RandomBot.id,
    RandomBot.level,
  );

  /// The value as the user gave it. The line of the wins names it.
  final String text;
  final String botId;
  final int level;

  /// The playout count of the search bot: the count of `search:<count>`,
  /// or [SearchBot.defaultPlayouts] for `search`. Null for every other bot.
  final int? playouts;

  /// The specification of this bot with [seed].
  BotSpec spec(int seed) =>
      BotSpec(botId: botId, level: level, seed: seed, playouts: playouts);
}

/// The options of the simulation runner.
final class _Options {
  const _Options({
    required this.matches,
    required this.seed,
    required this.target,
    required this.teams,
    required this.minWinRate,
    required this.joiners,
    required this.help,
  });

  /// Reads the command-line arguments. Both `--name value` and
  /// `--name=value` are accepted. Throws a [FormatException] with the
  /// problem for bad arguments.
  factory _Options.parse(List<String> arguments) {
    final values = <String, int>{'matches': 1000, 'seed': 1, 'target': 1000};
    const others = {'team-a', 'team-b', 'min-win-rate', 'joiners'};
    final seen = <String>{};
    _TeamBot? teamA;
    _TeamBot? teamB;
    double? minWinRate;
    int? joiners;
    var help = false;
    for (var i = 0; i < arguments.length; i++) {
      final argument = arguments[i];
      if (argument == '--help' || argument == '-h') {
        help = true;
        continue;
      }
      if (!argument.startsWith('--')) {
        throw FormatException('Unexpected argument "$argument".');
      }
      final equals = argument.indexOf('=');
      final name = argument.substring(2, equals < 0 ? null : equals);
      if (!values.containsKey(name) && !others.contains(name)) {
        throw FormatException('Unknown option "--$name".');
      }
      if (!seen.add(name)) {
        throw FormatException('Option "--$name" is given twice.');
      }
      final String text;
      if (equals >= 0) {
        text = argument.substring(equals + 1);
      } else if (i + 1 < arguments.length) {
        text = arguments[++i];
      } else {
        throw FormatException('Option "--$name" needs a value.');
      }
      switch (name) {
        case 'team-a':
          teamA = _TeamBot.parse(text, name);
        case 'team-b':
          teamB = _TeamBot.parse(text, name);
        case 'min-win-rate':
          final value = double.tryParse(text);
          if (value == null || !(value >= 0 && value <= 100)) {
            throw FormatException(
              '"$text" is no number from 0 to 100 (--$name).',
            );
          }
          minWinRate = value;
        case 'joiners':
          final value = int.tryParse(text);
          if (value == null || value < 1 || value >= seatCount) {
            throw FormatException(
              '"$text" is no number of joiners, 1 to 3 (--$name).',
            );
          }
          joiners = value;
        default:
          final value = int.tryParse(text);
          if (value == null) {
            throw FormatException('"$text" is no whole number (--$name).');
          }
          if (name != 'seed' && value < 1) {
            throw FormatException('--$name must be 1 or more.');
          }
          values[name] = value;
      }
    }
    final withTeams = teamA != null || teamB != null;
    final matches = values['matches']!;
    if (withTeams && matches.isOdd) {
      throw FormatException(
        '--matches must be even with a team option: each match seed is '
        'played 2 times ($matches given).',
      );
    }
    if (minWinRate != null && !withTeams) {
      throw const FormatException(
        '--min-win-rate needs a team option (--team-a or --team-b).',
      );
    }
    if (joiners != null && withTeams) {
      throw const FormatException(
        '--joiners takes no team option (--team-a or --team-b): a random '
        'bot plays each seat with no player.',
      );
    }
    return _Options(
      matches: matches,
      seed: values['seed']!,
      target: values['target']!,
      teams: withTeams
          ? [teamA ?? _TeamBot.random, teamB ?? _TeamBot.random]
          : null,
      minWinRate: minWinRate,
      joiners: joiners,
      help: help,
    );
  }

  final int matches;
  final int seed;
  final int target;

  /// The bots of team A and team B, or null with no team option.
  final List<_TeamBot>? teams;

  /// The gate of `--min-win-rate`, or null.
  final double? minWinRate;

  /// The number of joiners of `--joiners`, or null for a match of 4 bots
  /// with no game session.
  final int? joiners;
  final bool help;
}
