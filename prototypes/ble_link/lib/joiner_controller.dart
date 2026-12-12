import 'dart:async';

import 'package:flutter/foundation.dart';
import 'package:universal_ble/universal_ble.dart';

import 'ble_joiner.dart';
import 'link.dart';
import 'session.dart';

/// The joiner's behaviour around the link: pick a host, come back after a drop,
/// and run the repeated-connect test.
class JoinerController {
  final BleJoiner link;
  final Session session;
  final Log log;

  /// Hosts seen by the scan, by device id.
  final ValueNotifier<Map<String, BleDevice>> hosts = ValueNotifier({});

  /// What the controller is doing now, for the status line.
  final ValueNotifier<String> status = ValueNotifier('Scanning for hosts');

  bool autoReconnect = true;

  String? _hostId;
  String? _hostName;
  bool _busy = false;
  late final StreamSubscription<BleDevice> _scan;
  late final StreamSubscription<LinkEvent> _events;

  JoinerController(this.link, this.session, this.log) {
    _scan = link.foundHosts.listen((device) {
      hosts.value = {...hosts.value, device.deviceId: device};
    });
    _events = link.events.listen((event) {
      if (event is PeerDisconnected) _onDrop();
    });
  }

  Future<void> start() => link.startScan();

  /// Joins the host the user picked and reports the time to a working link.
  Future<void> join(BleDevice host) async {
    if (_busy) return;
    _busy = true;
    _hostId = host.deviceId;
    _hostName = host.name;
    try {
      await link.stopScan();
      final time = await _connectAndVerify(host.deviceId);
      log('Joined ${host.name ?? host.deviceId} in ${time.inMilliseconds} ms');
      status.value = 'Connected to ${host.name ?? host.deviceId}';
    } catch (e) {
      log('Join FAILED: $e');
      status.value = 'Join failed';
      await link.startScan();
    } finally {
      _busy = false;
    }
  }

  /// Connects and proves both directions with one small echo.
  Future<Duration> _connectAndVerify(String deviceId) async {
    final watch = Stopwatch()..start();
    await link.connect(deviceId);
    try {
      await session.echo(deviceId, size: 16, timeout: const Duration(seconds: 10));
    } catch (_) {
      await link.disconnect();
      rethrow;
    }
    return watch.elapsed;
  }

  void _onDrop() {
    if (_busy || _hostId == null) return;
    log('Link to the host dropped');
    if (!autoReconnect) {
      status.value = 'Disconnected';
      return;
    }
    _reconnect();
  }

  /// Tries for 2 minutes to get the link back and reports how long it took.
  Future<void> _reconnect() async {
    _busy = true;
    status.value = 'Reconnecting';
    final watch = Stopwatch()..start();
    try {
      while (watch.elapsed < const Duration(minutes: 2)) {
        try {
          await _connectAgain();
          log('Reconnected after ${watch.elapsed.inMilliseconds} ms');
          status.value = 'Connected to ${_hostName ?? _hostId}';
          return;
        } catch (e) {
          log('Reconnect attempt failed after ${watch.elapsed.inSeconds} s: $e');
        }
      }
      log('Reconnect GAVE UP after ${watch.elapsed.inSeconds} s');
      status.value = 'Disconnected';
    } finally {
      _busy = false;
    }
  }

  /// First asks the system for the device it already knows. When that fails,
  /// scans again, because some Android phones change their address.
  Future<void> _connectAgain() async {
    try {
      await _connectAndVerify(_hostId!);
      return;
    } catch (e) {
      log('Direct connect failed ($e), scanning');
    }
    final host = await _findHostByScan();
    _hostId = host.deviceId;
    await _connectAndVerify(host.deviceId);
  }

  Future<BleDevice> _findHostByScan() async {
    hosts.value = {};
    await link.startScan();
    try {
      // Android allows 5 scan starts in 30 s, so each scan runs 7 s.
      await Future<void>.delayed(const Duration(seconds: 7));
      final found = hosts.value.values.toList();
      final sameHost = found.where(
        (d) => d.deviceId == _hostId || (_hostName != null && d.name == _hostName),
      );
      if (sameHost.isNotEmpty) return sameHost.first;
      if (found.length == 1) {
        log('Host name not seen; taking the only host in range (${found.first.name})');
        return found.first;
      }
      throw StateError('host not found in scan (${found.length} hosts in range)');
    } finally {
      await link.stopScan();
    }
  }

  /// Disconnects and connects [count] times and reports how many attempts
  /// worked and how long they took.
  Future<void> runConnectLoop({int count = 20}) async {
    if (_busy || _hostId == null) {
      log('Connect loop needs a joined host and no other test running');
      return;
    }
    _busy = true;
    status.value = 'Connect loop running';
    final times = <Duration>[];
    try {
      for (var attempt = 1; attempt <= count; attempt++) {
        await link.disconnect();
        await Future<void>.delayed(const Duration(seconds: 2));
        final watch = Stopwatch()..start();
        try {
          await _connectAgain();
          times.add(watch.elapsed);
          log('Connect $attempt of $count: OK in ${watch.elapsed.inMilliseconds} ms');
        } catch (e) {
          log('Connect $attempt of $count: FAILED ($e)');
        }
      }
      times.sort();
      final median = times.isEmpty ? null : times[times.length ~/ 2];
      log('Connect loop finished: ${times.length} of $count OK'
          '${median == null ? '' : ', median ${median.inMilliseconds} ms, '
              'slowest ${times.last.inMilliseconds} ms'}');
      status.value = link.peers.isEmpty ? 'Disconnected' : 'Connected to ${_hostName ?? _hostId}';
    } finally {
      _busy = false;
    }
  }

  /// Leaves the host on purpose; no reconnect follows.
  Future<void> leave() async {
    _hostId = null;
    await link.disconnect();
    status.value = 'Scanning for hosts';
    await link.startScan();
  }

  Future<void> dispose() async {
    await _scan.cancel();
    await _events.cancel();
    await link.stopScan().catchError((Object _) {});
    await link.disconnect().catchError((Object _) {});
  }
}
