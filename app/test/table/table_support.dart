import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_host_link.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/table_controller.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_ble.dart';
import '../ble/fake_time.dart';
import '../support.dart' show playerText;

const second = Duration(seconds: 1);

/// Lets [time] pass, and then lets the phones of the test work until they
/// wait for a timer.
///
/// The fake radio answers in microtasks, which a pump runs. The end of a
/// stream subscription is a future of the root zone, which completes only
/// in real async: so each step is a turn of the real event loop and a
/// pump. A test of a screen never awaits a future of a controller, which
/// would not complete without these steps.
Future<void> settle(WidgetTester tester, [Duration? time]) async {
  if (time != null) await tester.pump(time);
  for (var i = 0; i < 4; i++) {
    await tester.runAsync(() => Future<void>.delayed(Duration.zero));
    await tester.pump();
  }
}

/// The Bluetooth parts of the phone [deviceId] on [radio], with a wake
/// lock that writes each call to [screenOn].
BluetoothParts partsOn(
  FakeRadio radio,
  String deviceId, {
  List<bool>? screenOn,
}) => BluetoothParts(
  peripheral: radio.peripheral(deviceId),
  central: radio.central(deviceId),
  keepScreenOn: (on) async => screenOn?.add(on),
);

/// A storage with the player [id] and, when given, the stored [name].
MemoryStorage playerStorage(String id, [String? name]) =>
    MemoryStorage({playerRecordKey: playerText(id, name)});

/// One phone of a table on the fake radio with no screen: its 2 ports, its
/// storage, its wake lock and its table controller.
///
/// With [time] the clock and the timers of the controller are those of the
/// fake time. Without it they are those of the test: the fake timers of a
/// widget test. With [storage] the phone has that storage, like an app
/// that starts again, and [name] and [playerId] do not count.
class TablePhone {
  TablePhone(
    this.radio,
    this.deviceId, {
    FakeTime? time,
    String? name,
    String playerId = 'bbbb000000000001',
    List<BotLevel> levels = appBotLevels,
    Duration botPace = Duration.zero,
    MemoryStorage? storage,
  }) : storage = storage ?? playerStorage(playerId, name) {
    peripheral = radio.peripheral(deviceId);
    central = radio.central(deviceId);
    controller = TableController(
      parts: BluetoothParts(
        peripheral: peripheral,
        central: central,
        keepScreenOn: (on) async {
          if (wakeLockFailure case final failure?) throw failure;
          screenOn.add(on);
        },
      ),
      storage: this.storage,
      levels: levels,
      clock: time?.now ?? DateTime.now,
      createTimer: time?.createTimer ?? Timer.new,
      botPace: botPace,
      log: log.add,
    );
  }

  final FakeRadio radio;
  final String deviceId;
  final MemoryStorage storage;
  late final FakePeripheralPort peripheral;
  late final FakeCentralPort central;
  late final TableController controller;

  /// Each call of the wake lock.
  final screenOn = <bool>[];

  /// When set, the wake lock fails with it.
  Exception? wakeLockFailure;

  /// The log lines of the controller and of what it holds.
  final log = <String>[];

  /// The log lines that hold [text].
  List<String> lines(String text) => [
    for (final line in log)
      if (line.contains(text)) line,
  ];

  /// The names of the tables that the phone has found.
  List<String> get tableNames => [
    for (final table in controller.tables) table.name,
  ];

  /// The name of the player of each seat, null for an empty seat.
  List<String?> get names => [
    for (final player in controller.seating!.seats) player?.name,
  ];

  // The steps of a test with no screen: each awaits the controller.

  Future<void> open() async {
    await controller.open();
    await pumpEventQueue();
  }

  Future<void> create() async {
    await controller.createTable();
    await pumpEventQueue();
  }

  /// Joins the table of the host phone [hostDeviceId].
  Future<void> join(String hostDeviceId) async {
    await controller.join(
      controller.tables.singleWhere((table) => table.deviceId == hostDeviceId),
    );
    await pumpEventQueue();
  }

  // The steps of a widget test: none awaits the controller.

  Future<void> openOn(WidgetTester tester) async {
    unawaited(controller.open());
    await settle(tester);
  }

  Future<void> createOn(WidgetTester tester) async {
    unawaited(controller.createTable());
    await settle(tester);
  }

  Future<void> joinOn(WidgetTester tester, String hostDeviceId) async {
    unawaited(
      controller.join(
        controller.tables.singleWhere(
          (table) => table.deviceId == hostDeviceId,
        ),
      ),
    );
    await settle(tester);
  }

  Future<void> leaveOn(WidgetTester tester) async {
    unawaited(controller.leaveTable());
    await settle(tester);
  }

  Future<void> closeOn(WidgetTester tester) async {
    unawaited(controller.close());
    await settle(tester);
  }
}

/// A host that refuses every joiner with [reason]: the host end of the
/// Bluetooth link with no table behind it. A host of another version of
/// the app answers a hello like this.
class RefusingHost {
  RefusingHost(FakeRadio radio, this.deviceId, this.reason)
    : link = BleHostLink(radio.peripheral(deviceId)) {
    link.events.listen((event) {
      if (event case MessageReceived(:final peerId)) {
        hellos++;
        unawaited(link.send(peerId, Refused(reason).toBytes()));
        unawaited(link.disconnect(peerId));
      }
    });
  }

  final String deviceId;
  final RefuseReason reason;
  final BleHostLink link;

  /// How many messages the joiners sent.
  int hellos = 0;

  Future<void> start(String name) => link.start(name);
}

/// Plays the seat of [session] with the heuristic bot, like a player that
/// taps: one move through the session for each view in which the match
/// waits for the seat. With [restAt] the player does not tap in that
/// phase: a round result stays on the screen.
class SeatPlayer {
  SeatPlayer(this.session, {this.restAt}) {
    session.addListener(_act);
    _act();
  }

  final GameSession session;

  /// The phase in which the player makes no move, or null.
  final Phase? restAt;
  final HeuristicBot _brain = HeuristicBot(
    const BotSpec(botId: HeuristicBot.id, level: HeuristicBot.level, seed: 0),
  );
  bool _busy = false;
  bool _stopped = false;

  /// Every reason with which the table rejected a move. A bomb of another
  /// seat in the moment of the move is one: the turn has gone on.
  final rejections = <RejectReason>[];

  void stop() {
    _stopped = true;
    session.removeListener(_act);
  }

  Future<void> _act() async {
    if (_stopped || _busy || session.failure != null) return;
    if (!session.view.mustAct) return;
    if (session.view.view.phase == restAt) return;
    _busy = true;
    final move = _brain.choose(
      BotRequest(
        view: session.view.view,
        mustAct: true,
        budget: Table.defaultBotBudget,
      ),
    )!;
    final reason = await session.send(move);
    if (reason != null) rejections.add(reason);
    _busy = false;
    unawaited(_act());
  }
}
