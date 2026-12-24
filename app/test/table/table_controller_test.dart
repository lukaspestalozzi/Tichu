import 'dart:async';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_host_link.dart';
import 'package:tichu_app/ble/ble_joiner_link.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/table_controller.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_ble.dart';
import '../ble/fake_time.dart';
import 'table_support.dart';

void main() {
  late FakeRadio radio;
  late FakeTime time;
  final phones = <TablePhone>[];

  setUp(() {
    radio = FakeRadio();
    time = FakeTime();
    phones.clear();
  });

  tearDown(() async {
    for (final phone in phones) {
      await phone.controller.close();
    }
  });

  /// A phone of the test with fake time. With [name] the player has a
  /// stored name.
  TablePhone phone(
    String deviceId, {
    String? name,
    String? playerId,
    List<BotLevel> levels = appBotLevels,
  }) {
    final phone = TablePhone(
      radio,
      deviceId,
      time: time,
      name: name,
      playerId: playerId ?? 'aaaa00000000000${phones.length}',
      levels: levels,
    );
    phones.add(phone);
    return phone;
  }

  /// A host with an open table.
  Future<TablePhone> hostOf(String deviceId, String name) async {
    final host = phone(deviceId, name: name);
    await host.open();
    await host.create();
    expect(host.controller.stage, TableStage.openTable);
    return host;
  }

  /// A phone that has joined the table of [host].
  Future<TablePhone> joinerOf(
    TablePhone host,
    String deviceId,
    String name,
  ) async {
    final joiner = phone(deviceId, name: name);
    await joiner.open();
    await joiner.join(host.deviceId);
    expect(joiner.controller.stage, TableStage.openTable);
    return joiner;
  }

  group('E03-REQ-42 the tables nearby', () {
    test('a new controller does nothing until it is opened', () {
      final anna = phone('phone-a', name: 'Anna');
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.ready, isFalse);
      expect(anna.controller.searching, isFalse);
      expect(anna.controller.tables, isEmpty);
      expect(anna.central.calls, isEmpty);
    });

    test('2 hosts advertise: the phone lists both tables by the names of '
        'their hosts, and the screen stays as it is', () async {
      await hostOf('host-1', 'Berta');
      await hostOf('host-2', 'Carl');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();

      final controller = anna.controller;
      expect(controller.stage, TableStage.looking);
      expect(controller.ready, isTrue);
      expect(controller.searching, isTrue);
      expect(controller.problem, isNull);
      expect(anna.tableNames, ['Berta', 'Carl']);
      expect(controller.seating, isNull);
      expect(controller.session, isNull);
      // E03-REQ-34: a phone that only looks keeps no screen on.
      expect(anna.screenOn, isEmpty);
    });

    test('a tap on a table: the phone connects, gets a seat and shows the '
        'seating; the search has ended', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      var changes = 0;
      anna.controller.addListener(() => changes++);

      final joining = anna.controller.join(anna.controller.tables.single);
      expect(anna.controller.stage, TableStage.joining);
      expect(anna.controller.tableName, 'Berta');
      await joining;
      await pumpEventQueue();

      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.controller.isHost, isFalse);
      expect(anna.controller.seat, 1);
      expect(anna.names, ['Berta', 'Anna', null, null]);
      expect(anna.controller.linked, isTrue);
      expect(anna.controller.tables, isEmpty);
      expect(anna.central.scanning, isNull);
      expect(changes, greaterThan(1));
      expect(host.names, ['Berta', 'Anna', null, null]);
    });

    test('a host that does not answer: the phone keeps trying until the '
        'player goes back, and then looks for tables again', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      host.peripheral.reachable = false;

      await anna.join('host-1');
      expect(anna.controller.stage, TableStage.joining);
      expect(anna.controller.linked, isFalse);
      await time.elapse(const Duration(seconds: 40));
      expect(anna.controller.stage, TableStage.joining);
      expect(
        anna.central.calls.where((call) => call == 'connect host-1').length,
        greaterThan(2),
      );
      expect(anna.screenOn, [true]);

      await anna.controller.leaveTable();
      await pumpEventQueue();
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, isNull);
      expect(anna.controller.searching, isTrue);
      expect(anna.screenOn, [true, false]);
      // No attempt goes on.
      final calls = anna.central.calls.length;
      await time.elapse(const Duration(seconds: 40));
      expect(
        anna.central.calls.skip(calls).where((c) => c.startsWith('connect')),
        isEmpty,
      );
    });
  });

  group('E03-REQ-39 the name of the player', () {
    test('with no stored name the phone has none, and neither creates nor '
        'joins a table', () async {
      await hostOf('host-1', 'Berta');
      final anna = phone('phone-a');
      await anna.open();
      expect(anna.controller.name, isNull);

      await anna.controller.createTable();
      expect(anna.controller.stage, TableStage.looking);
      await anna.controller.join(anna.controller.tables.single);
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.peripheral.advertising, isNull);
      expect(anna.screenOn, isEmpty);
    });

    test('the name that the player gives is stored, with no space around '
        'it, and the table has it', () async {
      final anna = phone('phone-a');
      await anna.open();
      expect(anna.controller.setName('  Anna '), isTrue);
      expect(anna.controller.name, 'Anna');
      await pumpEventQueue();
      expect(anna.storage.values[playerNameKey], 'Anna');

      await anna.create();
      expect(anna.names, ['Anna', null, null, null]);
      expect(anna.peripheral.advertising!.name, 'Anna');
    });

    test('a text that is no name is not taken', () async {
      final anna = phone('phone-a');
      await anna.open();
      expect(anna.controller.setName('   '), isFalse);
      expect(anna.controller.setName('abcdefghijklmnopq'), isFalse);
      expect(anna.controller.name, isNull);
      await pumpEventQueue();
      expect(anna.storage.values.containsKey(playerNameKey), isFalse);
    });

    test('a stored name is used, also after a restart of the app; a stored '
        'name that is empty or too long counts as none', () async {
      final first = phone('phone-a');
      await first.open();
      first.controller.setName('Anna');
      await pumpEventQueue();
      await first.controller.close();

      // The app starts again: the same storage.
      final again = TableController(
        parts: partsOn(radio, 'phone-a2'),
        storage: first.storage,
        clock: time.now,
        createTimer: time.createTimer,
        log: (_) {},
      );
      addTearDown(again.close);
      await again.open();
      expect(again.name, 'Anna');

      for (final stored in ['', '  ', 'abcdefghijklmnopq']) {
        final bad = phone('phone-${stored.length}');
        bad.storage.values[playerNameKey] = stored;
        await bad.open();
        expect(bad.controller.name, isNull, reason: '"$stored"');
      }
    });

    test('the long name of a host: the list has its first 8 bytes, the '
        'seating has the whole name', () async {
      final host = await hostOf('host-1', 'Bartholomäus XVI');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      expect(anna.tableNames, ['Bartholo']);
      await anna.join(host.deviceId);
      expect(anna.names.first, 'Bartholomäus XVI');
    });
  });

  group('the open table of the host', () {
    test('"Create a table": the player sits at seat 0, each seat has the '
        'level "Rules" with a seed of its own, and the target points are '
        '1,000', () async {
      final host = phone('host-1', name: 'Berta');
      await host.open();
      final creating = host.controller.createTable();
      expect(host.controller.stage, TableStage.opening);
      await creating;
      await pumpEventQueue();

      final controller = host.controller;
      expect(controller.stage, TableStage.openTable);
      expect(controller.isHost, isTrue);
      expect(controller.seat, 0);
      expect(host.names, ['Berta', null, null, null]);
      expect(controller.linked, isTrue);
      expect(controller.targetPoints, 1000);
      expect(controller.levelOf(0), isNull);
      for (var seat = 1; seat < seatCount; seat++) {
        final level = controller.levelOf(seat)!;
        expect(level.level, rulesBotLevel.level);
        expect(level.botId, HeuristicBot.id);
      }
      final seed = time.now().millisecondsSinceEpoch;
      expect(controller.botOf(1)!.seed, seed * 4 + 1);
      expect(controller.botOf(3)!.seed, seed * 4 + 3);
      expect(host.peripheral.advertising, (
        serviceId: tableServiceId,
        name: 'Berta',
      ));
      // The search for tables has ended.
      expect(host.central.scanning, isNull);
      expect(controller.tables, isEmpty);
      expect(controller.session, isNull);
    });

    test('E03-REQ-44: "Start match" is off with no joiner and on with '
        'one', () async {
      final host = await hostOf('host-1', 'Berta');
      expect(host.controller.canStart, isFalse);
      host.controller.startMatch();
      expect(host.controller.session, isNull);
      expect(host.controller.stage, TableStage.openTable);

      final anna = await joinerOf(host, 'phone-a', 'Anna');
      expect(host.controller.canStart, isTrue);
      // Only the host starts.
      expect(anna.controller.canStart, isFalse);
      anna.controller.startMatch();
      expect(anna.controller.session, isNull);
    });

    test('E03-REQ-40: the host player picks 500 target points: host and '
        'joiner show 500, and the match has the target 500', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      expect(anna.controller.targetPoints, 1000);

      host.controller.setTargetPoints(500);
      await pumpEventQueue();
      expect(host.controller.targetPoints, 500);
      expect(anna.controller.targetPoints, 500);

      // Only the host chooses.
      anna.controller.setTargetPoints(250);
      await pumpEventQueue();
      expect(host.controller.targetPoints, 500);
      expect(anna.controller.targetPoints, 500);

      host.controller.startMatch();
      await pumpEventQueue();
      expect(host.controller.session!.view.view.targetPoints, 500);
      expect(anna.controller.session!.view.view.targetPoints, 500);
      // Only before the start.
      host.controller.setTargetPoints(250);
      expect(host.controller.targetPoints, 500);
    });

    test('E03-REQ-41, INV-2: the host player picks the level of an empty '
        'seat: every phone shows the level with its limits, and the match '
        'seats that bot there', () async {
      final strong = searchStrongBotLevel.withLimits(
        deals: 400,
        budget: const Duration(seconds: 2),
      );
      // The levels of the host have other limits than those of the app.
      final host = phone(
        'host-1',
        name: 'Berta',
        levels: [randomBotLevel, rulesBotLevel, searchBotLevel, strong],
      );
      await host.open();
      await host.create();
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      expect(host.controller.levels.last, strong);

      host.controller.setLevel(2, randomBotLevel);
      host.controller.setLevel(3, strong);
      await pumpEventQueue();

      for (final controller in [host.controller, anna.controller]) {
        expect(controller.levelOf(0), isNull);
        expect(controller.levelOf(1), isNull);
        expect(controller.levelOf(2)!.level, RandomBot.level);
        expect(controller.levelOf(2)!.hasLimits, isFalse);
        final level = controller.levelOf(3)!;
        expect(level.level, searchStrongBotLevel.level);
        expect(level.botId, SearchBot.id);
        // The limits of the host, not those of this phone.
        expect(level.deals, 400);
        expect(level.budget, const Duration(seconds: 2));
        expect(level.information, InformationAccess.seatView);
      }
      // Only the host chooses.
      anna.controller.setLevel(2, rulesBotLevel);
      await pumpEventQueue();
      expect(host.controller.levelOf(2)!.level, RandomBot.level);

      final seed = time.now().millisecondsSinceEpoch;
      host.controller.startMatch();
      await pumpEventQueue();
      final holders = host.controller.session!.view.holders;
      expect(holders[2], BotHolder(randomBotLevel.spec(seed * 4 + 2)));
      expect(holders[3], BotHolder(strong.spec(seed * 4 + 3)));
      expect(anna.controller.session!.view.holders, holders);
    });

    test('E03-REQ-41: a joiner takes a seat for which the host player '
        'chose a level, and leaves again: the seat shows the player, and '
        'then the level of before', () async {
      final host = await hostOf('host-1', 'Berta');
      host.controller.setLevel(1, searchBotLevel);
      expect(host.controller.levelOf(1)!.level, SearchBot.level);

      final anna = await joinerOf(host, 'phone-a', 'Anna');
      expect(host.names, ['Berta', 'Anna', null, null]);
      expect(host.controller.levelOf(1), isNull);
      expect(anna.controller.levelOf(1), isNull);

      await anna.controller.leaveTable();
      await pumpEventQueue();
      expect(host.names, ['Berta', null, null, null]);
      expect(host.controller.levelOf(1)!.level, SearchBot.level);
      expect(host.controller.canStart, isFalse);
    });

    test('E03-REQ-43: a host, 2 joiners and one empty seat: every phone '
        'has the same seating and its own seat', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      final carl = await joinerOf(host, 'phone-c', 'Carl');

      for (final each in [host, anna, carl]) {
        expect(each.names, ['Berta', 'Anna', 'Carl', null]);
        expect(each.controller.levelOf(3)!.level, rulesBotLevel.level);
        expect(each.controller.levelOf(2), isNull);
      }
      expect(host.controller.seat, 0);
      expect(anna.controller.seat, 1);
      expect(carl.controller.seat, 2);
    });

    test('E03-REQ-43, E03-REQ-06: the host player swaps 2 seats: both '
        'holders swap on every phone, and a moved joiner has its new '
        'seat', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      final carl = await joinerOf(host, 'phone-c', 'Carl');
      host.controller.setLevel(3, searchBotLevel);

      // A joiner and the empty seat.
      host.controller.swapSeats(1, 3);
      await pumpEventQueue();
      for (final each in [host, anna, carl]) {
        expect(each.names, ['Berta', null, 'Carl', 'Anna']);
        // The level stays with the seat number.
        expect(each.controller.levelOf(1)!.level, rulesBotLevel.level);
        expect(each.controller.levelOf(3), isNull);
      }
      expect(anna.controller.seat, 3);

      // The host player and a joiner.
      host.controller.swapSeats(0, 2);
      await pumpEventQueue();
      for (final each in [host, anna, carl]) {
        expect(each.names, ['Carl', null, 'Berta', 'Anna']);
      }
      expect(host.controller.seat, 2);
      expect(carl.controller.seat, 0);

      // Only the host swaps, and only before the start.
      anna.controller.swapSeats(0, 3);
      await pumpEventQueue();
      expect(host.names, ['Carl', null, 'Berta', 'Anna']);
      host.controller.startMatch();
      await pumpEventQueue();
      host.controller.swapSeats(0, 3);
      expect(host.names, ['Carl', null, 'Berta', 'Anna']);
      expect(host.controller.session!.seat, 2);
      expect(anna.controller.session!.seat, 3);
      expect(carl.controller.session!.seat, 0);
    });
  });

  group('E03-REQ-44 the start of the match', () {
    test('the host starts with 1 joiner: both phones have the game session '
        'of their seat with their own hand, and the bots of the host play '
        'the 2 empty seats', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      var changes = 0;
      anna.controller.addListener(() => changes++);

      host.controller.startMatch();
      expect(host.controller.stage, TableStage.match);
      expect(host.controller.session, isA<LocalGameSession>());
      await pumpEventQueue();

      expect(anna.controller.stage, TableStage.match);
      expect(changes, greaterThan(0));
      final ours = host.controller.session!;
      final theirs = anna.controller.session!;
      expect(ours.seat, 0);
      expect(theirs.seat, 1);
      expect(ours.view.view.hand, hasLength(8));
      expect(theirs.view.view.hand, hasLength(8));
      expect(theirs.view.view.hand, isNot(ours.view.view.hand));
      expect(theirs.view.holders, ours.view.holders);
      expect(ours.view.holders.sublist(0, 2), const [
        HumanHolder('Berta'),
        HumanHolder('Anna'),
      ]);
      expect(ours.view.holders[2], isA<BotHolder>());
      expect(ours.view.holders[3], isA<BotHolder>());
      expect(ours.view.view.targetPoints, 1000);
      expect(host.controller.canStart, isFalse);
      expect(host.lines('table match:'), hasLength(1));

      // The 2 players and the bots play: the match goes on.
      final players = [SeatPlayer(ours), SeatPlayer(theirs)];
      await pumpEventQueue();
      expect(ours.view.stateVersion, greaterThan(8));
      expect(theirs.view.stateVersion, ours.view.stateVersion);
      for (final player in players) {
        player.stop();
      }
    });

    test('E03-REQ-45: the host leaves the match: the session of the joiner '
        'has the failure "ended by the host", and the joiner stays in its '
        'match with no problem of the list', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      host.controller.startMatch();
      await pumpEventQueue();
      final session = anna.controller.session!;

      await host.controller.close();
      await pumpEventQueue();

      expect(
        session.failure,
        isA<TableClosed>().having(
          (closed) => closed.reason,
          'reason',
          TableClosedReason.endedByHost,
        ),
      );
      expect(anna.controller.stage, TableStage.match);
      expect(anna.controller.session, same(session));
      expect(anna.controller.problem, isNull);
      expect(host.peripheral.advertising, isNull);
      expect(host.screenOn, [true, false]);
      // The joiner goes home.
      await anna.controller.close();
      expect(anna.screenOn, [true, false]);
    });

    test('E03-REQ-45: a joiner whose table is lost for 60 s during the '
        'match has the failure "lost" at its session', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      host.controller.startMatch();
      await pumpEventQueue();
      final session = anna.controller.session!;

      host.peripheral.reachable = false;
      radio.breakConnection(anna.central);
      await pumpEventQueue();
      expect(anna.controller.linked, isFalse);
      expect(session.failure, isNull);
      await time.elapse(const Duration(seconds: 59));
      expect(session.failure, isNull);
      await time.elapse(const Duration(seconds: 1));

      expect(
        session.failure,
        isA<TableClosed>().having(
          (closed) => closed.reason,
          'reason',
          TableClosedReason.lost,
        ),
      );
      expect(anna.controller.stage, TableStage.match);
    });

    test('a saved solo match is neither read, written nor deleted by a '
        'table', () async {
      final host = phone('host-1', name: 'Berta');
      host.storage.values[savedSoloMatchKey] = 'the saved match';
      await host.open();
      await host.create();
      final anna = phone('phone-a', name: 'Anna');
      anna.storage.values[savedSoloMatchKey] = 'another saved match';
      await anna.open();
      await anna.join('host-1');
      host.controller.startMatch();
      await pumpEventQueue();
      final players = [
        SeatPlayer(host.controller.session!),
        SeatPlayer(anna.controller.session!),
      ];
      await pumpEventQueue();
      for (final player in players) {
        player.stop();
      }
      await host.controller.close();
      await anna.controller.close();

      expect(host.storage.values[savedSoloMatchKey], 'the saved match');
      expect(anna.storage.values[savedSoloMatchKey], 'another saved match');
      expect(host.storage.values.keys, {
        savedSoloMatchKey,
        playerIdKey,
        playerNameKey,
      });
    });
  });

  group('E03-REQ-47 the host refuses the join', () {
    test('the table is full: the phone is back on the list with the '
        'reason, and it asks no second time', () async {
      final host = await hostOf('host-1', 'Berta');
      await joinerOf(host, 'phone-a', 'Anna');
      await joinerOf(host, 'phone-c', 'Carl');
      await joinerOf(host, 'phone-d', 'Dora');
      final emil = phone('phone-e', name: 'Emil');
      await emil.open();

      await emil.join('host-1');
      await pumpEventQueue();

      expect(emil.controller.stage, TableStage.looking);
      expect(emil.controller.problem, TableProblem.tableFull);
      expect(emil.controller.seating, isNull);
      expect(emil.controller.searching, isTrue);
      expect(emil.tableNames, ['Berta']);
      expect(emil.lines('the host refused this phone: tableFull'), [
        'the host refused this phone: tableFull',
      ]);
      expect(emil.screenOn, [true, false]);
      // The table joiner is closed: no second hello after the pause of
      // the link.
      await time.elapse(const Duration(seconds: 30));
      expect(host.lines('refused: tableFull'), hasLength(1));
      expect(host.names, ['Berta', 'Anna', 'Carl', 'Dora']);
      // The next step takes the text away.
      await emil.controller.retry();
      expect(emil.controller.problem, isNull);
    });

    test('the host runs another version of the app: the phone is back on '
        'the list with that reason, and it asks no second time', () async {
      final other = RefusingHost(radio, 'host-9', RefuseReason.versionMismatch);
      await other.start('Old app');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      expect(anna.tableNames, ['Old app']);

      await anna.join('host-9');
      await pumpEventQueue();

      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.versionMismatch);
      expect(other.hellos, 1);
      await time.elapse(const Duration(seconds: 30));
      expect(other.hellos, 1);
      await other.link.close();
    });
  });

  group('E03-REQ-48 Bluetooth is not ready', () {
    test('Bluetooth is off at the start: the problem says so, no search '
        'runs, and "Try again" starts the search when it is on', () async {
      await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      anna.peripheral.state = HostingState.bluetoothOff;
      await anna.open();

      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.bluetoothOff);
      expect(anna.controller.searching, isFalse);
      expect(anna.central.scanning, isNull);
      expect(anna.lines('no search for tables: Bluetooth is off'), [
        'no search for tables: Bluetooth is off',
      ]);

      // Still off.
      await anna.controller.retry();
      expect(anna.controller.problem, TableProblem.bluetoothOff);

      anna.peripheral.state = HostingState.ready;
      await anna.controller.retry();
      await pumpEventQueue();
      expect(anna.controller.problem, isNull);
      expect(anna.controller.searching, isTrue);
      expect(anna.tableNames, ['Berta']);
    });

    test('Bluetooth goes off while the list shows: the problem says so and '
        'the list is empty; Bluetooth comes back: the search starts '
        'again', () async {
      await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      expect(anna.tableNames, ['Berta']);

      anna.central.switchBluetooth(on: false);
      await pumpEventQueue();
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.bluetoothOff);
      expect(anna.controller.searching, isFalse);
      expect(anna.controller.tables, isEmpty);
      expect(anna.central.scanning, isNull);

      anna.central.switchBluetooth(on: true);
      await pumpEventQueue();
      expect(anna.controller.problem, isNull);
      expect(anna.controller.searching, isTrue);
      expect(anna.tableNames, ['Berta']);
    });

    test('the app has no Bluetooth permission: the problem says so, with a '
        'log line', () async {
      final anna = phone('phone-a', name: 'Anna');
      anna.central.permissionDenied = true;
      await anna.open();

      expect(anna.controller.problem, TableProblem.noPermission);
      expect(anna.controller.searching, isFalse);
      expect(anna.lines('no search for tables'), [
        'no search for tables: FakeBleFailure: permission denied',
      ]);

      // The player allows it in the settings of the phone.
      anna.central.permissionDenied = false;
      await anna.controller.retry();
      expect(anna.controller.problem, isNull);
      expect(anna.controller.searching, isTrue);
    });

    test('the scan does not start: the problem "radio failure" and a log '
        'line', () async {
      final anna = phone('phone-a', name: 'Anna');
      anna.central.failScan = true;
      await anna.open();

      expect(anna.controller.problem, TableProblem.radioFailure);
      expect(anna.controller.searching, isFalse);
      expect(anna.lines('no search for tables'), [
        'no search for tables: FakeBleFailure: the scan does not start',
      ]);
    });

    test('a phone that cannot advertise taps "Create a table": the problem '
        'says that it can join tables only, and the list goes on', () async {
      await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      anna.peripheral.state = HostingState.noPeripheralMode;
      await anna.open();
      // The phone looks for tables like every phone.
      expect(anna.controller.problem, isNull);
      expect(anna.tableNames, ['Berta']);

      await anna.create();

      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.noPeripheralMode);
      expect(anna.controller.searching, isTrue);
      expect(anna.tableNames, ['Berta']);
      expect(anna.peripheral.starts, 0);
      expect(anna.lines('no table'), ['no table: this phone cannot advertise']);
      expect(anna.screenOn, [true, false]);
      // It can join.
      await anna.join('host-1');
      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.controller.problem, isNull);
    });

    test('Bluetooth is off at "Create a table": the problem says so', () async {
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      anna.peripheral.state = HostingState.bluetoothOff;
      await anna.create();
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.bluetoothOff);
      expect(anna.controller.searching, isFalse);
      expect(anna.peripheral.starts, 0);
    });

    test('the radio does not advertise: the problem "radio failure" and a '
        'log line; with the answer "no permission" before, the problem '
        'names the permission', () async {
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      anna.peripheral.startFailure = const FakeBleFailure('no advertising');
      await anna.create();
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.radioFailure);
      expect(anna.lines('no table'), [
        'no table: FakeBleFailure: no advertising',
      ]);
      expect(anna.controller.seating, isNull);
      expect(anna.peripheral.stops, 1);

      // An Android phone answers "no permission" until the first start,
      // which asks the player.
      anna.peripheral.state = HostingState.noPermission;
      await anna.create();
      expect(anna.controller.problem, TableProblem.noPermission);

      // The player says yes.
      anna.peripheral.startFailure = null;
      await anna.create();
      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.controller.problem, isNull);
    });

    test('an iPhone that does not know the state of its radio yet: the '
        'phone asks again for a short time', () async {
      final anna = phone('phone-a', name: 'Anna');
      anna.peripheral.state = HostingState.unknown;
      final opening = anna.controller.open();
      await pumpEventQueue();
      expect(anna.controller.searching, isFalse);
      anna.peripheral.state = HostingState.ready;
      await time.elapse(const Duration(milliseconds: 100));
      await opening;
      expect(anna.controller.searching, isTrue);
      expect(anna.controller.problem, isNull);
    });
  });

  group('E03-REQ-42 the table is gone before the start', () {
    test('the host leaves the open table: the joiner is back on the list '
        'with the reason', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');

      await host.controller.leaveTable();
      await pumpEventQueue();

      expect(host.controller.stage, TableStage.looking);
      expect(host.controller.problem, isNull);
      expect(host.peripheral.advertising, isNull);
      expect(host.screenOn, [true, false]);
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.tableClosed);
      expect(anna.controller.seating, isNull);
      expect(anna.controller.searching, isTrue);
      expect(anna.screenOn, [true, false]);
    });

    test('the link is lost for 60 s: the joiner shows in between that it '
        'has no link, and is then back on the list with the '
        'reason', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');

      host.peripheral.reachable = false;
      radio.breakConnection(anna.central);
      await pumpEventQueue();
      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.controller.linked, isFalse);
      await time.elapse(const Duration(seconds: 59));
      expect(anna.controller.stage, TableStage.openTable);
      await time.elapse(const Duration(seconds: 1));
      await pumpEventQueue();

      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.tableLost);
      expect(anna.screenOn, [true, false]);
    });

    test('the link breaks and comes back: the joiner has a seat '
        'again', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');

      radio.breakConnection(anna.central);
      await pumpEventQueue();
      expect(anna.controller.linked, isFalse);
      expect(host.names, ['Berta', null, null, null]);
      await time.elapse(BleJoinerLink.retryPause);

      expect(anna.controller.linked, isTrue);
      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.controller.seat, 1);
      expect(host.names, ['Berta', 'Anna', null, null]);
    });
  });

  group('a table with no bots in its seating, and a match that runs', () {
    test('a table of the link test names no bot and no target points: the '
        'phone has no level for an empty seat', () async {
      // The host end of the link test: a table host with no choice.
      final port = radio.peripheral('host-7');
      final link = BleHostLink(port);
      await link.start('Tester');
      final table = TableHost(link: link, playerId: 'p-host', playerName: 'T');
      addTearDown(table.close);
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      await anna.join('host-7');

      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.names, ['T', 'Anna', null, null]);
      expect(anna.controller.levelOf(2), isNull);
      expect(anna.controller.botOf(2), isNull);
      expect(anna.controller.targetPoints, isNull);
    });

    test('a bot specification that names no level of this app: the phone '
        'shows what the specification says', () async {
      final port = radio.peripheral('host-7');
      final link = BleHostLink(port);
      await link.start('Tester');
      final table = TableHost(link: link, playerId: 'p-host', playerName: 'T')
        ..setBot(
          2,
          const BotSpec(
            botId: 'oracle',
            level: 9,
            seed: 1,
            playouts: 7,
            budget: Duration(seconds: 3),
          ),
        );
      addTearDown(table.close);
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      await anna.join('host-7');

      final level = anna.controller.levelOf(2)!;
      expect(level.level, 9);
      expect(level.botId, 'oracle');
      expect(level.deals, 7);
      expect(level.budget, const Duration(seconds: 3));
      expect(level.information, InformationAccess.seatView);
    });

    test('a phone joins a table whose match runs: it waits with no seat, '
        'and the end of the table brings it back to the list', () async {
      final host = await hostOf('host-1', 'Berta');
      await joinerOf(host, 'phone-a', 'Anna');
      host.controller.startMatch();
      await pumpEventQueue();
      final carl = phone('phone-c', name: 'Carl');
      await carl.open();
      expect(carl.tableNames, ['Berta']);

      await carl.join('host-1');

      expect(carl.controller.stage, TableStage.openTable);
      expect(carl.controller.seat, isNull);
      expect(carl.controller.seating, isNotNull);
      expect(carl.controller.session, isNull);

      await host.controller.close();
      await pumpEventQueue();
      expect(carl.controller.stage, TableStage.looking);
      expect(carl.controller.problem, TableProblem.tableClosed);
    });
  });

  group('E03-REQ-34 the screen stays on at a table', () {
    test('from "Create a table" to the way back, and from the join to the '
        'way home', () async {
      final host = phone('host-1', name: 'Berta');
      await host.open();
      expect(host.screenOn, isEmpty);
      await host.create();
      expect(host.screenOn, [true]);
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      await anna.join('host-1');
      expect(anna.screenOn, [true]);

      host.controller.startMatch();
      await pumpEventQueue();
      expect(host.screenOn, [true]);
      expect(anna.screenOn, [true]);

      await anna.controller.close();
      expect(anna.screenOn, [true, false]);
      await host.controller.leaveTable();
      expect(host.screenOn, [true, false]);
      // A second close does nothing.
      await host.controller.close();
      await host.controller.close();
      expect(host.screenOn, [true, false]);
      expect(host.controller.stage, TableStage.leaving);
    });

    test('a phone with no wake lock still plays: one log line for each '
        'call', () async {
      final host = phone('host-1', name: 'Berta');
      host.wakeLockFailure = const FakeBleFailure('no wake lock here');
      await host.open();
      await host.create();
      expect(host.controller.stage, TableStage.openTable);
      expect(host.lines('no wake lock'), [
        'no wake lock: FakeBleFailure: no wake lock here',
      ]);
      await joinerOf(host, 'phone-a', 'Anna');
      host.controller.startMatch();
      expect(host.controller.session, isNotNull);
    });
  });

  group('the end of the controller', () {
    test('dispose closes the table of a host', () async {
      final host = await hostOf('host-1', 'Berta');
      final anna = await joinerOf(host, 'phone-a', 'Anna');
      host.controller.dispose();
      await pumpEventQueue();
      expect(host.peripheral.advertising, isNull);
      expect(host.screenOn, [true, false]);
      expect(anna.controller.problem, TableProblem.tableClosed);
    });

    test('dispose while the phone looks for tables ends the scan, and '
        'Bluetooth that comes back later starts none', () async {
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      expect(anna.central.scanning, isNotNull);
      anna.controller.dispose();
      await pumpEventQueue();
      expect(anna.central.scanning, isNull);
      anna.central.switchBluetooth(on: false);
      anna.central.switchBluetooth(on: true);
      await pumpEventQueue();
      expect(anna.central.scanning, isNull);
    });

    test('a controller that is closed in the moment of its opening starts '
        'no scan', () async {
      final anna = phone('phone-a', name: 'Anna');
      final opening = anna.controller.open();
      await anna.controller.close();
      await opening;
      await pumpEventQueue();
      expect(anna.central.scanning, isNull);
      expect(anna.controller.searching, isFalse);
    });
  });

  group('review: the radio of a real phone', () {
    test('the radio tells its state when the phone starts to listen, while '
        'the phone shows its permission question: one request, and the '
        'search starts after the answer', () async {
      await hostOf('host-1', 'Berta');
      final anna = phone('phone-a', name: 'Anna');
      final answer = Completer<void>();
      anna.central.holdPermissions = answer.future;

      final opening = anna.controller.open();
      await pumpEventQueue();
      // The plugin sends the state of Bluetooth to a new listener.
      anna.central.switchBluetooth(on: true);
      await pumpEventQueue();
      expect(anna.controller.problem, isNull);

      answer.complete();
      await opening;
      await pumpEventQueue();
      expect(anna.controller.problem, isNull);
      expect(anna.controller.searching, isTrue);
      expect(anna.tableNames, ['Berta']);
      expect(anna.lines('no search for tables'), isEmpty);
    });

    test('a phone that may not use Bluetooth and whose radio says "not on" '
        'at the start reads the permission text, not "Bluetooth is '
        'off"', () async {
      final anna = phone('phone-a', name: 'Anna');
      anna.central.permissionDenied = true;

      final opening = anna.controller.open();
      await pumpEventQueue();
      anna.central.switchBluetooth(on: false);
      await opening;
      await pumpEventQueue();

      expect(anna.controller.problem, TableProblem.noPermission);
      expect(anna.controller.searching, isFalse);
    });

    test('"Back" while the radio still starts to advertise, then "Create a '
        'table" again: the first start is over before the second one, and '
        'the second table advertises', () async {
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      final started = Completer<void>();
      anna.peripheral.holdStart = started.future;

      final first = anna.controller.createTable();
      await pumpEventQueue();
      expect(anna.controller.stage, TableStage.opening);
      expect(anna.peripheral.starts, 1);

      final back = anna.controller.leaveTable();
      await pumpEventQueue();
      // The phone waits for its radio.
      expect(anna.controller.stage, TableStage.leaving);
      final second = anna.controller.createTable();
      await pumpEventQueue();
      expect(anna.peripheral.starts, 1);

      anna.peripheral.holdStart = null;
      started.complete();
      await first;
      await back;
      await second;
      await pumpEventQueue();
      expect(anna.controller.stage, TableStage.looking);
      expect(anna.peripheral.advertising, isNull);
      expect(anna.screenOn, [true, false]);

      await anna.create();
      expect(anna.controller.stage, TableStage.openTable);
      expect(anna.peripheral.advertising?.name, 'Anna');
      expect(anna.screenOn, [true, false, true]);
    });

    test('an Android phone whose first start to advertise fails with the '
        'permission in place reads a radio failure, not the permission '
        'text', () async {
      final anna = phone('phone-a', name: 'Anna');
      await anna.open();
      // Android answers "no permission" before the first start.
      anna.peripheral.state = HostingState.noPermission;
      anna.peripheral.startFailure = const FakeBleFailure('data too large');
      final asked = Completer<void>();
      anna.peripheral.holdStart = asked.future;
      final creating = anna.controller.createTable();
      await pumpEventQueue();
      // The start has asked the player, who said yes.
      anna.peripheral.state = HostingState.ready;
      asked.complete();
      await creating;
      await pumpEventQueue();

      expect(anna.controller.stage, TableStage.looking);
      expect(anna.controller.problem, TableProblem.radioFailure);
    });
  });
}
