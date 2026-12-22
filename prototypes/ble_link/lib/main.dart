import 'dart:async';
import 'dart:math';

import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';
import 'package:universal_ble/universal_ble.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import 'ble_host.dart';
import 'ble_joiner.dart';
import 'joiner_controller.dart';
import 'session.dart';

void main() => runApp(const MaterialApp(title: 'BLE link prototype', home: PrototypePage()));

enum Role { none, host, joiner }

class PrototypePage extends StatefulWidget {
  const PrototypePage({super.key});

  @override
  State<PrototypePage> createState() => _PrototypePageState();
}

class _PrototypePageState extends State<PrototypePage> with WidgetsBindingObserver {
  /// 7 characters, so the name fits in a BLE advertisement.
  final _name = 'TI-${Random().nextInt(0x10000).toRadixString(16).padLeft(4, '0').toUpperCase()}';
  final _log = <String>[];
  final _started = DateTime.now();

  Role _role = Role.none;
  Session? _session;
  BleHost? _host;
  JoinerController? _joiner;

  @override
  void initState() {
    super.initState();
    WidgetsBinding.instance.addObserver(this);
    UniversalBle.onAvailabilityChange = (state) => _addLog('Bluetooth: ${state.name}');
    _addLog('This device is $_name');
  }

  @override
  void dispose() {
    WidgetsBinding.instance.removeObserver(this);
    super.dispose();
  }

  @override
  void didChangeAppLifecycleState(AppLifecycleState state) => _addLog('App is ${state.name}');

  void _addLog(String line) {
    final elapsed = DateTime.now().difference(_started);
    final stamp = '${elapsed.inMinutes.toString().padLeft(3, '0')}:'
        '${(elapsed.inSeconds % 60).toString().padLeft(2, '0')}.'
        '${(elapsed.inMilliseconds % 1000).toString().padLeft(3, '0')}';
    debugPrint('$stamp $line');
    if (!mounted) return;
    setState(() => _log.add('$stamp $line'));
  }

  Future<void> _run(String what, Future<void> Function() action) async {
    try {
      await action();
    } catch (e) {
      _addLog('$what FAILED: $e');
    }
  }

  Future<void> _startHost() => _run('Start host', () async {
        await UniversalBle.requestPermissions();
        final host = BleHost(_addLog);
        final session = Session(host, name: _name, log: _addLog);
        session.peerNames.addListener(_refresh);
        host.events.listen((event) => _addLog('${event.runtimeType}: ${event.peerId}'));
        setState(() {
          _role = Role.host;
          _host = host;
          _session = session;
        });
        await WakelockPlus.enable();
        await host.start(_name);
      });

  Future<void> _startJoiner() => _run('Start joiner', () async {
        await UniversalBle.requestPermissions();
        final link = BleJoiner(_addLog);
        final session = Session(link, name: _name, log: _addLog);
        final joiner = JoinerController(link, session, _addLog);
        session.peerNames.addListener(_refresh);
        joiner.hosts.addListener(_refresh);
        joiner.status.addListener(_refresh);
        setState(() {
          _role = Role.joiner;
          _joiner = joiner;
          _session = session;
        });
        await WakelockPlus.enable();
        await joiner.start();
      });

  Future<void> _stop() => _run('Stop', () async {
        final session = _session, host = _host, joiner = _joiner;
        setState(() {
          _role = Role.none;
          _session = null;
          _host = null;
          _joiner = null;
        });
        await session?.dispose();
        await joiner?.dispose();
        await host?.stop();
        await WakelockPlus.disable();
        _addLog('Stopped');
      });

  void _refresh() {
    if (mounted) setState(() {});
  }

  void _toggleSoak() {
    final session = _session!;
    session.soakRunning ? session.stopSoak() : session.startSoak(onDone: _refresh);
    _refresh();
  }

  @override
  Widget build(BuildContext context) {
    final session = _session;
    final joiner = _joiner;
    return Scaffold(
      appBar: AppBar(title: Text('BLE link prototype · $_name')),
      body: Padding(
        padding: const EdgeInsets.all(12),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Wrap(
              spacing: 8,
              runSpacing: 8,
              children: [
                if (_role == Role.none) ...[
                  FilledButton(onPressed: _startHost, child: const Text('Host a table')),
                  FilledButton(onPressed: _startJoiner, child: const Text('Join a table')),
                ] else
                  OutlinedButton(onPressed: _stop, child: const Text('Stop')),
                if (session != null) ...[
                  FilledButton.tonal(
                    onPressed: () => session.echoAll(size: 4096),
                    child: const Text('Echo 4 kB'),
                  ),
                  FilledButton.tonal(
                    onPressed: _toggleSoak,
                    child: Text(session.soakRunning ? 'Stop soak' : 'Soak 60 min'),
                  ),
                ],
                if (joiner != null) ...[
                  FilledButton.tonal(
                    onPressed: () => joiner.runConnectLoop(),
                    child: const Text('Connect ×20'),
                  ),
                  FilledButton.tonal(onPressed: joiner.leave, child: const Text('Leave')),
                ],
              ],
            ),
            const SizedBox(height: 8),
            if (_role == Role.host)
              Text('Hosting as $_name. Joiners: '
                  '${session!.peerNames.value.values.join(', ').ifEmpty('none')}'),
            if (joiner != null) ...[
              Text(joiner.status.value),
              Row(
                children: [
                  Checkbox(
                    value: joiner.autoReconnect,
                    onChanged: (value) => setState(() => joiner.autoReconnect = value!),
                  ),
                  const Text('Reconnect after a drop'),
                ],
              ),
              if (session!.peerNames.value.isEmpty)
                for (final host in joiner.hosts.value.values)
                  ListTile(
                    dense: true,
                    title: Text(host.name ?? '(no name)'),
                    subtitle: Text('${host.deviceId} · ${host.rssi} dBm'),
                    trailing: FilledButton(
                      onPressed: () => joiner.join(host),
                      child: const Text('Join'),
                    ),
                  ),
            ],
            const Divider(),
            Row(
              children: [
                Text('Log (${_log.length} lines)'),
                const Spacer(),
                TextButton(
                  onPressed: () => Clipboard.setData(ClipboardData(text: _log.join('\n'))),
                  child: const Text('Copy log'),
                ),
                TextButton(
                  onPressed: () => setState(_log.clear),
                  child: const Text('Clear'),
                ),
              ],
            ),
            Expanded(
              child: ListView.builder(
                reverse: true,
                itemCount: _log.length,
                itemBuilder: (context, index) => Text(
                  _log[_log.length - 1 - index],
                  style: const TextStyle(fontFamily: 'monospace', fontSize: 12),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}

extension on String {
  String ifEmpty(String fallback) => isEmpty ? fallback : this;
}
