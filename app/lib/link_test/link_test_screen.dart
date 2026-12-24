import 'dart:ui' show ErrorCallback, PlatformDispatcher;

import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_engine/tichu_engine.dart' show Phase, seatCount;

import '../ble/ble_ports.dart';
import '../l10n/app_localizations.dart';
import '../storage.dart';
import 'link_test_controller.dart';

/// What the link test needs from the phone: its Bluetooth radio and its
/// wake lock. `main.dart` makes the real ones, a test passes fakes.
final class LinkTestParts {
  const LinkTestParts({
    required this.peripheral,
    required this.central,
    required this.keepScreenOn,
  });

  final BlePeripheralPort peripheral;
  final BleCentralPort central;

  /// Turns the wake lock of the phone on and off (E03-REQ-34).
  final Future<void> Function(bool on) keepScreenOn;
}

/// The text of [problem] in the language of [l10n].
String linkTestProblemText(AppLocalizations l10n, LinkTestProblem problem) =>
    switch (problem) {
      LinkTestProblem.bluetoothOff => l10n.linkTestProblemBluetoothOff,
      LinkTestProblem.noPermission => l10n.linkTestProblemNoPermission,
      LinkTestProblem.noPeripheralMode => l10n.linkTestProblemNoPeripheralMode,
      LinkTestProblem.radioFailure => l10n.linkTestProblemRadioFailure,
      LinkTestProblem.tableFull => l10n.linkTestProblemTableFull,
      LinkTestProblem.versionMismatch => l10n.linkTestProblemVersionMismatch,
      LinkTestProblem.tableEnded => l10n.linkTestProblemTableEnded,
      LinkTestProblem.tableLost => l10n.linkTestProblemTableLost,
    };

/// The link test (E03-REQ-35): a plain screen on which a phone hosts or
/// joins a table over Bluetooth, with the controls on the left and the log
/// on the right. The lines of the log are English in every language: they
/// go into the project thread.
///
/// The screen owns its [LinkTestController]. While the phone has a role,
/// no arrow and no back gesture leaves the screen: the player taps "Leave"
/// first, so the table and the log do not go by accident. A screen that
/// goes away with a role ends the role.
///
/// While the screen is open, an error that no code caught goes to the log
/// too: the log is the one thing that leaves a phone.
class LinkTestScreen extends StatefulWidget {
  const LinkTestScreen({super.key, required this.parts, required this.storage});

  final LinkTestParts parts;

  /// Where the app keeps the player id.
  final AppStorage storage;

  @override
  State<LinkTestScreen> createState() => _LinkTestScreenState();
}

class _LinkTestScreenState extends State<LinkTestScreen> {
  late final LinkTestController _controller = LinkTestController(
    peripheral: widget.parts.peripheral,
    central: widget.parts.central,
    storage: widget.storage,
    keepScreenOn: widget.parts.keepScreenOn,
  );

  /// The handler of uncaught errors that the screen found and put back
  /// at its end.
  ErrorCallback? _onErrorBefore;

  /// What the last "Copy log" did, for the screen.
  String? _copyResult;

  @override
  void initState() {
    super.initState();
    final before = _onErrorBefore = PlatformDispatcher.instance.onError;
    PlatformDispatcher.instance.onError = (error, stack) {
      _controller.logError(error, stack);
      return before?.call(error, stack) ?? false;
    };
  }

  @override
  void dispose() {
    PlatformDispatcher.instance.onError = _onErrorBefore;
    _controller.dispose();
    super.dispose();
  }

  /// "Copy log" and "Copy short log": [lines] go to the clipboard, and the
  /// screen says what happened.
  Future<void> _copy(List<String> lines) async {
    final l10n = AppLocalizations.of(context);
    String result;
    try {
      await Clipboard.setData(ClipboardData(text: lines.join('\n')));
      result = l10n.linkTestCopied(lines.length);
    } on PlatformException catch (error) {
      // The clipboard belongs to the phone: it can refuse a long text.
      _controller.note('log not copied: $error');
      result = l10n.linkTestNotCopied;
    }
    if (mounted) setState(() => _copyResult = result);
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: _controller,
      builder: (context, _) => PopScope(
        canPop: _controller.role == LinkTestRole.none,
        child: Scaffold(
          body: SafeArea(
            child: Row(
              crossAxisAlignment: CrossAxisAlignment.start,
              children: [
                SizedBox(
                  width: 270,
                  child: ListView(
                    padding: const EdgeInsets.all(8),
                    children: _controls(context),
                  ),
                ),
                const VerticalDivider(width: 1),
                Expanded(child: _log(context)),
              ],
            ),
          ),
        ),
      ),
    );
  }

  /// The left side: the title, what the phone does now, and its buttons.
  List<Widget> _controls(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    final controller = _controller;
    final role = controller.role;
    final problem = controller.problem;
    final seating = controller.seating;
    final view = controller.view;
    final round = controller.reconnectRound;
    const gap = SizedBox(height: 6);
    return [
      Row(
        children: [
          IconButton(
            key: const Key('link-test-back'),
            tooltip: l10n.linkTestBack,
            onPressed: role == LinkTestRole.none
                ? () => Navigator.of(context).pop()
                : null,
            icon: const Icon(Icons.arrow_back),
          ),
          Expanded(
            child: Text(l10n.linkTest, style: theme.textTheme.titleMedium),
          ),
        ],
      ),
      if (problem != null) ...[
        Text(
          linkTestProblemText(l10n, problem),
          key: const Key('link-problem'),
          style: TextStyle(color: theme.colorScheme.error),
        ),
        gap,
      ],
      if (role == LinkTestRole.none) ...[
        FilledButton(
          key: const Key('link-host'),
          onPressed: controller.hostTable,
          child: Text(l10n.linkTestHost),
        ),
        gap,
        FilledButton(
          key: const Key('link-join'),
          onPressed: controller.findTables,
          child: Text(l10n.linkTestJoin),
        ),
      ],
      if (role == LinkTestRole.finder) ...[
        Text(l10n.linkTestTables, style: theme.textTheme.titleSmall),
        if (controller.tables.isEmpty)
          Text(l10n.linkTestNoTables, key: const Key('link-no-tables')),
        for (final table in controller.tables) ...[
          gap,
          OutlinedButton(
            key: Key('link-table-${table.deviceId}'),
            onPressed: () => controller.join(table),
            child: Text(
              l10n.linkTestTable(
                table.name.isEmpty ? l10n.linkTestNoName : table.name,
                table.deviceId,
              ),
            ),
          ),
        ],
      ],
      if (role == LinkTestRole.joiner)
        Text(
          controller.linked ? l10n.linkTestLinked : l10n.linkTestNotLinked,
          key: const Key('link-status'),
        ),
      if (seating != null)
        for (var seat = 0; seat < seatCount; seat++)
          Text(
            (seat == controller.seat
                ? l10n.linkTestSeatOwn
                : l10n.linkTestSeat)(
              seat,
              seating[seat]?.name ?? l10n.linkTestSeatEmpty,
            ),
            key: Key('link-seat-$seat'),
          ),
      if (view != null) ...[
        gap,
        Text(
          l10n.linkTestMatch(
            view.stateVersion,
            view.view.totals[0],
            view.view.totals[1],
          ),
          key: const Key('link-match'),
        ),
        if (view.view.phase == Phase.matchEnd)
          Text(l10n.linkTestMatchEnded, key: const Key('link-match-ended')),
      ],
      if (role == LinkTestRole.host && view == null)
        for (final points in const [
          LinkTestController.shortMatch,
          LinkTestController.longMatch,
        ]) ...[
          gap,
          FilledButton(
            key: Key('link-start-$points'),
            onPressed: controller.canStart
                ? () => controller.startMatch(points)
                : null,
            child: Text(l10n.linkTestStart(points)),
          ),
        ],
      if (role == LinkTestRole.joiner && view != null) ...[
        gap,
        OutlinedButton(
          key: const Key('link-reconnect'),
          onPressed: controller.canReconnect
              ? controller.reconnect20Times
              : null,
          child: Text(
            round == null
                ? l10n.linkTestReconnect(LinkTestController.reconnectRounds)
                : l10n.linkTestReconnectRound(
                    round,
                    LinkTestController.reconnectRounds,
                  ),
          ),
        ),
      ],
      if (role != LinkTestRole.none && role != LinkTestRole.leaving) ...[
        gap,
        OutlinedButton(
          key: const Key('link-leave'),
          onPressed: controller.leave,
          child: Text(l10n.linkTestLeave),
        ),
      ],
    ];
  }

  /// The right side: the 2 copy buttons and the log with its newest line
  /// at the bottom.
  Widget _log(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final lines = _controller.log;
    return Column(
      crossAxisAlignment: CrossAxisAlignment.end,
      children: [
        Padding(
          padding: const EdgeInsets.fromLTRB(8, 4, 8, 0),
          child: Wrap(
            alignment: WrapAlignment.end,
            crossAxisAlignment: WrapCrossAlignment.center,
            spacing: 8,
            children: [
              if (_copyResult case final result?)
                Text(result, key: const Key('link-copy-result')),
              OutlinedButton(
                key: const Key('link-copy-short-log'),
                onPressed: () => _copy(_controller.shortLog),
                child: Text(l10n.linkTestCopyShortLog),
              ),
              OutlinedButton(
                key: const Key('link-copy-log'),
                onPressed: () => _copy(_controller.log),
                child: Text(l10n.linkTestCopyLog),
              ),
            ],
          ),
        ),
        Expanded(
          child: ListView.builder(
            key: const Key('link-log'),
            reverse: true,
            padding: const EdgeInsets.all(8),
            itemCount: lines.length,
            itemBuilder: (context, index) => Text(
              lines[lines.length - 1 - index],
              style: const TextStyle(fontFamily: 'monospace', fontSize: 11),
            ),
          ),
        ),
      ],
    );
  }
}
