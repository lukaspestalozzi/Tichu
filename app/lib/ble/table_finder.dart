import 'dart:async';

import 'ble_ports.dart';

/// The tables nearby (E03-REQ-32): what a scan for the table service
/// finds, each table one time, with the name in its advertisement.
///
/// A table that is gone stays in the list until the next [start].
final class TableFinder {
  /// A finder on [port] that does not scan yet. It calls [onChange] after
  /// each change of [tables].
  TableFinder(this._port, {required this._onChange});

  final BleCentralPort _port;
  final void Function() _onChange;
  final List<FoundTable> _tables = [];
  StreamSubscription<FoundTable>? _results;

  /// The tables that the scan has found, in the order in which they came.
  List<FoundTable> get tables => List.unmodifiable(_tables);

  /// Starts a scan with an empty list. Completes with an [Exception] when
  /// the radio does not start the scan.
  Future<void> start() async {
    await stop();
    _tables.clear();
    final results = _port.scanResults.listen(_onFound);
    try {
      await _port.startScan(tableServiceId);
    } on Exception {
      await results.cancel();
      rethrow;
    }
    _results = results;
  }

  /// Ends the scan. Does nothing when no scan runs.
  Future<void> stop() async {
    final results = _results;
    if (results == null) return;
    _results = null;
    await results.cancel();
    await _port.stopScan();
  }

  void _onFound(FoundTable table) {
    final index = _tables.indexWhere((old) => old.deviceId == table.deviceId);
    if (index < 0) {
      _tables.add(table);
    } else if (_tables[index] != table) {
      // The same phone with another name.
      _tables[index] = table;
    } else {
      return;
    }
    _onChange();
  }
}
