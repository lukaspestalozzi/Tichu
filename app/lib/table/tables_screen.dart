import 'dart:async';

import 'package:material_ui/material_ui.dart';
import 'package:tichu_table/tichu_table.dart'
    show GameSession, LocalGameSession, Seating;

import '../ble/ble_ports.dart' show FoundTable;
import '../ble/bluetooth_parts.dart';
import '../bot_levels.dart';
import '../l10n/app_localizations.dart';
import '../look.dart';
import '../match/match_screen.dart';
import '../match/styles.dart';
import '../storage.dart';
import 'name_sheet.dart';
import 'open_table_view.dart';
import 'rejoin.dart';
import 'table_controller.dart';

/// "Play with friends": the Bluetooth tables nearby with "Create a table"
/// (E03-REQ-42), then the open table of the phone (E03-REQ-43), then its
/// match on the match screen of the solo match (E03-REQ-44, E03-REQ-45).
///
/// The screen owns one [TableController] for the whole visit. It asks for
/// the name of the player before the first table (E03-REQ-39). It opens
/// the match screen one time, when the controller has the game session.
/// When the player leaves the match, the phone leaves the table and this
/// screen goes with it: the player is on the home screen.
class TablesScreen extends StatefulWidget {
  const TablesScreen({
    super.key,
    required this.parts,
    required this.storage,
    this.levels = appBotLevels,
    this.botPace = LocalGameSession.defaultBotPace,
    this.rejoin,
    this.memoryHelper = true,
  });

  /// The switch of the memory helper of this phone, for the match screen
  /// (E04-REQ-15).
  final bool memoryHelper;

  /// The table that the player goes back to, or null (E03-REQ-51): the
  /// phone looks for it and joins it with no tap.
  final RejoinRecord? rejoin;

  /// The radio and the wake lock of the phone.
  final BluetoothParts parts;

  /// Where the app keeps the player id and the name of the player.
  final AppStorage storage;

  /// The bot levels that the host player can choose for an empty seat,
  /// with the limits of the level screen.
  final List<BotLevel> levels;

  /// The pause before a move of a bot at a table that this phone hosts.
  final Duration botPace;

  @override
  State<TablesScreen> createState() => _TablesScreenState();
}

class _TablesScreenState extends State<TablesScreen> {
  late final TableController _controller;
  late TableStage _stage;
  Seating? _seating;

  /// True from the moment when the match screen opens: the visit ends
  /// with the match.
  bool _matchOpened = false;

  /// The route of this screen: sheets and menus lie on it.
  ModalRoute<void>? _route;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    _route = ModalRoute.of(context);
  }

  @override
  void initState() {
    super.initState();
    _controller = TableController(
      parts: widget.parts,
      storage: widget.storage,
      levels: widget.levels,
      botPace: widget.botPace,
    )..addListener(_onChange);
    _stage = _controller.stage;
    unawaited(_controller.open(rejoin: widget.rejoin));
  }

  @override
  void dispose() {
    // The controller leaves its table and ends its search.
    _controller
      ..removeListener(_onChange)
      ..dispose();
    super.dispose();
  }

  void _onChange() {
    final stage = _controller.stage;
    final seating = _controller.seating;
    // A sheet of a table that is gone would change nothing, and a sheet of
    // a seat must not turn into the sheet of another holder under the
    // finger.
    final stale =
        _stage == TableStage.openTable &&
        (stage != _stage || seating != _seating);
    _stage = stage;
    _seating = seating;
    final session = _controller.session;
    if (session != null && !_matchOpened) {
      _matchOpened = true;
      _closeSheets();
      _openMatch(session);
    } else if (stale) {
      _closeSheets();
    }
  }

  /// Closes the sheets and menus that lie on this screen.
  void _closeSheets() {
    final route = _route;
    if (!mounted || route == null || !route.isActive) return;
    Navigator.of(context).popUntil((other) => other == route);
  }

  void _openMatch(GameSession session) {
    unawaited(
      Navigator.of(context)
          .push(
            MaterialPageRoute<void>(
              // No "Play again" at a table (E03-REQ-45).
              builder: (context) => MatchScreen(
                session: session,
                onPlayAgain: null,
                table: _controller,
                memoryHelper: widget.memoryHelper,
              ),
            ),
          )
          .then((_) => _afterMatch()),
    );
  }

  /// The player has left the match screen, which has disposed the session:
  /// this screen goes too, its controller leaves the table, and the player
  /// is home.
  void _afterMatch() {
    if (!mounted) return;
    _closeSheets();
    Navigator.of(context).pop();
  }

  /// Goes on with [step] when the player has a name. Asks for the name
  /// first when the app has none (E03-REQ-39).
  Future<void> _withName(void Function() step) async {
    if (_controller.name == null) {
      final name = await showNameSheet(context);
      if (name == null || !mounted) return;
      if (!_controller.setName(name)) return;
    }
    step();
  }

  void _create() => _withName(() => unawaited(_controller.createTable()));

  void _join(FoundTable table) =>
      _withName(() => unawaited(_controller.join(table)));

  @override
  Widget build(BuildContext context) => MediaQuery.withClampedTextScaling(
    maxScaleFactor: 1.15,
    child: ListenableBuilder(
      listenable: _controller,
      builder: (context, _) {
        final stage = _controller.stage;
        return PopScope(
          // From the list the back button of the phone leads home. From a
          // table it leads to the list, like "Leave" and "Back".
          canPop: stage == TableStage.looking,
          onPopInvokedWithResult: (didPop, _) {
            if (!didPop) unawaited(_controller.leaveTable());
          },
          child: Scaffold(
            // The name sheet moves for the keyboard. The screen under it
            // stays as it is.
            resizeToAvoidBottomInset: false,
            body: Wood(
              child: SafeArea(
                child: switch (stage) {
                  TableStage.looking => _list(context),
                  TableStage.openTable => OpenTableView(
                    controller: _controller,
                  ),
                  TableStage.opening => _wait(context, back: true),
                  TableStage.joining => _wait(context, back: true),
                  // The match screen lies on this one.
                  TableStage.match => const SizedBox.expand(),
                  TableStage.leaving =>
                    _matchOpened
                        ? const SizedBox.expand()
                        : _wait(context, back: false),
                },
              ),
            ),
          ),
        );
      },
    ),
  );

  /// The column of buttons at the right, as on the home screen.
  Widget _side(List<Widget> buttons) => SizedBox(
    width: OpenTableView.side,
    child: Center(
      child: SingleChildScrollView(
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          spacing: 8,
          children: [
            for (final button in buttons)
              SizedBox(height: OpenTableView.button, child: button),
          ],
        ),
      ),
    ),
  );

  Widget _back(BuildContext context, String key, VoidCallback onPressed) =>
      OutlinedButton(
        key: Key(key),
        onPressed: onPressed,
        child: Text(AppLocalizations.of(context).tableBack),
      );

  /// The phone opens, joins or leaves a table: one line on the wood.
  Widget _wait(BuildContext context, {required bool back}) {
    final l10n = AppLocalizations.of(context);
    final name = _controller.tableName;
    return Padding(
      padding: const EdgeInsets.all(12),
      child: Row(
        children: [
          Expanded(
            child: Column(
              mainAxisAlignment: MainAxisAlignment.center,
              spacing: 6,
              children: [
                if (_controller.stage == TableStage.joining)
                  Text(
                    name.isEmpty ? l10n.tableNoName : l10n.tableOfHost(name),
                    key: const Key('table-wait-name'),
                    textAlign: TextAlign.center,
                    style: nameStyle,
                  ),
                Text(
                  switch (_controller.stage) {
                    TableStage.opening => l10n.tableOpening,
                    TableStage.joining => l10n.tableConnecting,
                    _ => l10n.tableClosing,
                  },
                  key: const Key('table-wait'),
                  textAlign: TextAlign.center,
                  style: messageStyle,
                ),
              ],
            ),
          ),
          const SizedBox(width: 12),
          _side([
            if (back) _back(context, 'table-back', _controller.leaveTable),
          ]),
        ],
      ),
    );
  }

  /// The tables nearby on a paper sheet, and the buttons.
  Widget _list(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context).textTheme;
    final problem = _controller.problem;
    final tables = _controller.tables;
    return Padding(
      key: const Key('tables-list'),
      padding: const EdgeInsets.all(12),
      child: Row(
        children: [
          Expanded(
            child: Column(
              crossAxisAlignment: CrossAxisAlignment.stretch,
              children: [
                Text(
                  l10n.playWithFriends,
                  key: const Key('tables-title'),
                  maxLines: 1,
                  overflow: TextOverflow.ellipsis,
                  style: theme.titleLarge,
                ),
                const SizedBox(height: 8),
                Expanded(
                  child: DecoratedBox(
                    decoration: sheetDecoration,
                    child: OnPaper(
                      child: Material(
                        type: MaterialType.transparency,
                        child: _sheet(context, problem, tables),
                      ),
                    ),
                  ),
                ),
              ],
            ),
          ),
          const SizedBox(width: 12),
          _side([
            FilledButton(
              key: const Key('table-create'),
              onPressed: _controller.ready ? _create : null,
              child: Text(l10n.tableCreate),
            ),
            _back(context, 'tables-back', () => Navigator.of(context).pop()),
            // The last place, which is empty without the button: no other
            // button moves. A search that runs or starts needs no second
            // start.
            if (_controller.ready &&
                !_controller.searching &&
                !_controller.startingSearch &&
                problem != null)
              OutlinedButton(
                key: const Key('table-try-again'),
                onPressed: _controller.retry,
                child: FittedBox(
                  fit: BoxFit.scaleDown,
                  child: Text(l10n.tableTryAgain),
                ),
              )
            else
              const SizedBox(),
          ]),
        ],
      ),
    );
  }

  /// What the paper sheet of the list says: a problem of the phone or of
  /// the last table, and the tables that the search has found.
  Widget _sheet(
    BuildContext context,
    TableProblem? problem,
    List<FoundTable> tables,
  ) {
    final l10n = AppLocalizations.of(context);
    final looks = _controller.searching || _controller.startingSearch;
    final target = looks ? _controller.rejoinTarget : null;
    return ListView(
      padding: const EdgeInsets.fromLTRB(14, 10, 14, 10),
      children: [
        Text(
          l10n.tablesNearby,
          style: Theme.of(context).dialogTheme.titleTextStyle,
        ),
        if (problem != null)
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Text(
              tableProblemText(l10n, problem),
              key: const Key('tables-problem'),
              style: strongText,
            ),
          ),
        if (target != null)
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Text(
              target.name.isEmpty
                  ? l10n.tableRejoinLookingNoName
                  : l10n.tableRejoinLooking(target.name),
              key: const Key('tables-rejoin'),
              style: strongText,
            ),
          )
        else if (tables.isEmpty && _controller.searching)
          Padding(
            padding: const EdgeInsets.only(top: 6),
            child: Text(
              l10n.tablesNone,
              key: const Key('tables-none'),
              style: sheetText,
            ),
          ),
        for (final table in tables)
          InkWell(
            key: Key('table-${table.deviceId}'),
            onTap: () => _join(table),
            child: Container(
              constraints: const BoxConstraints(minHeight: 44),
              alignment: Alignment.centerLeft,
              decoration: const BoxDecoration(
                border: Border(bottom: BorderSide(color: Look.line)),
              ),
              child: Text(
                table.name.isEmpty
                    ? l10n.tableNoName
                    : l10n.tableOfHost(table.name),
                style: sheetText.copyWith(fontWeight: FontWeight.w700),
              ),
            ),
          ),
      ],
    );
  }
}

/// What the list of tables says about [problem] (E03-REQ-47, E03-REQ-48).
String tableProblemText(AppLocalizations l10n, TableProblem problem) =>
    switch (problem) {
      TableProblem.bluetoothOff => l10n.tableProblemBluetoothOff,
      TableProblem.noPermission => l10n.tableProblemNoPermission,
      TableProblem.noPeripheralMode => l10n.tableProblemNoPeripheralMode,
      TableProblem.radioFailure => l10n.tableProblemRadioFailure,
      TableProblem.tableFull => l10n.tableProblemTableFull,
      TableProblem.versionMismatch => l10n.tableProblemVersionMismatch,
      TableProblem.tableClosed => l10n.tableProblemClosed,
      TableProblem.tableLost => l10n.tableProblemLost,
    };
