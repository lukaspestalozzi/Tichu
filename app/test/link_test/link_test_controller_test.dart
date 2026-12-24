import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/link_test/link_test_controller.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_ble.dart';
import '../ble/fake_time.dart';
import '../support.dart';

const second = Duration(seconds: 1);
const ms = Duration(milliseconds: 1);

/// One phone of a link test on the fake radio: its 2 ports, its storage,
/// its wake lock and its controller.
class Phone {
  Phone(this.radio, this.time, this.deviceId, String playerId, {int mtu = 185})
    : storage = MemoryStorage({playerRecordKey: playerText(playerId)}) {
    peripheral = radio.peripheral(deviceId);
    central = radio.central(deviceId, mtu: mtu);
    controller = LinkTestController(
      peripheral: peripheral,
      central: central,
      storage: storage,
      keepScreenOn: (on) async => screenOn.add(on),
      clock: time.now,
      createTimer: time.createTimer,
    );
  }

  final FakeRadio radio;
  final FakeTime time;
  final String deviceId;
  final MemoryStorage storage;
  late final FakePeripheralPort peripheral;
  late final FakeCentralPort central;
  late final LinkTestController controller;

  /// Each call of the wake lock.
  final screenOn = <bool>[];

  /// The log lines with no time.
  List<String> get lines => [
    for (final line in controller.log) line.substring('09:00:00.000 '.length),
  ];

  /// The first log line that starts with [start], with no time.
  String line(String start) => lines.firstWhere(
    (line) => line.startsWith(start),
    orElse: () => fail('no log line starts with "$start" in\n$lines'),
  );

  /// The log lines that start with [start], with no time.
  List<String> linesWith(String start) => [
    for (final line in lines)
      if (line.startsWith(start)) line,
  ];

  Phase? get phase => controller.view?.view.phase;
}

void main() {
  late FakeRadio radio;
  late FakeTime time;
  late Phone host;
  late Phone phone1;
  late Phone phone2;

  setUp(() {
    radio = FakeRadio();
    time = FakeTime();
    host = Phone(radio, time, 'host-phone', 'aaaa000000000000');
    phone1 = Phone(radio, time, 'phone-1', 'bbbb000000000001');
    phone2 = Phone(radio, time, 'phone-2', 'cccc000000000002', mtu: 23);
  });

  /// [phone] looks for tables and joins the one table that it finds.
  Future<void> join(Phone phone) async {
    await phone.controller.findTables();
    await pumpEventQueue();
    await phone.controller.join(phone.controller.tables.single);
    await pumpEventQueue();
  }

  /// The host opens its table, and [joiners] join one after the other.
  Future<void> openTable([List<Phone>? joiners]) async {
    await host.controller.hostTable();
    for (final phone in joiners ?? [phone1, phone2]) {
      await join(phone);
    }
  }

  /// Lets time pass in steps of 1 s until [done], at most [limit] steps.
  Future<void> elapseUntil(bool Function() done, {int limit = 5000}) async {
    for (var step = 0; !done(); step++) {
      if (step == limit) fail('not there after $limit s');
      await time.elapse(second);
    }
  }

  /// The match of the table has started, and every seat has decided about
  /// its Grand Tichu.
  Future<void> startMatch() async {
    host.controller.startMatch(LinkTestController.shortMatch);
    await elapseUntil(() => host.phase == Phase.exchange);
  }

  group('E03-REQ-35 the host of the link test', () {
    test('"Host a table" opens a table with the name of the phone and '
        'advertises it', () async {
      expect(host.controller.role, LinkTestRole.none);
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.host);
      expect(host.controller.problem, isNull);
      expect(host.peripheral.advertising, (
        serviceId: tableServiceId,
        name: 'Phone aa',
      ));
      expect(host.controller.seat, 0);
      expect(host.controller.seating![0]!.name, 'Phone aaaa');
      expect(host.controller.seating![0]!.id, 'aaaa000000000000');
      expect(host.lines, contains('hosting the table "Phone aaaa"'));
      expect(host.controller.canStart, isFalse);
      await host.controller.leave();
    });

    test('2 joiners join, "Start" with the short length: every phone '
        'reaches the end of the match with the score of the host, and a '
        'bot plays every seat on its own phone', () async {
      await openTable();
      expect(host.controller.canStart, isTrue);
      expect(
        [for (final player in host.controller.seating!.seats) player?.name],
        ['Phone aaaa', 'Phone bbbb', 'Phone cccc', null],
      );
      host.controller.startMatch(LinkTestController.shortMatch);
      expect(host.controller.canStart, isFalse);
      await pumpEventQueue();
      final phones = [host, phone1, phone2];
      for (final phone in phones) {
        expect(phone.controller.view!.view.targetPoints, 250);
      }
      // No stand-in bot: each human seat is played from its own phone.
      expect(
        [
          for (final holder in host.controller.view!.holders)
            holder is HumanHolder,
        ],
        [true, true, true, false],
      );
      await elapseUntil(
        () => phones.every((phone) => phone.phase == Phase.matchEnd),
      );
      final totals = host.controller.view!.view.totals;
      expect(totals.any((total) => total >= 250), isTrue);
      for (final phone in phones) {
        expect(phone.controller.view!.view.totals, totals);
        expect(
          phone.controller.view!.stateVersion,
          host.controller.view!.stateVersion,
        );
        expect(phone.linesWith('match ended'), [
          'match ended: ${totals[0]} : ${totals[1]}',
        ]);
        expect(phone.linesWith('move rejected'), isEmpty);
      }
      for (final phone in phones) {
        await phone.controller.leave();
      }
      // The numbers of the snapshots, when the phone leaves.
      expect(
        host.line('snapshots sent'),
        matches(
          RegExp(r'^snapshots sent: \d+, largest \d+ B, longest delay 0 ms$'),
        ),
      );
      expect(
        phone1.line('snapshots received'),
        matches(RegExp(r'^snapshots received: \d+, largest \d+ B$')),
      );
      expect(time.pending, 0);
    });

    test('"Start" with the long length starts a match to 5,000 '
        'points', () async {
      await openTable([phone1]);
      host.controller.startMatch(LinkTestController.longMatch);
      await pumpEventQueue();
      expect(host.controller.view!.view.targetPoints, 5000);
      expect(phone1.controller.view!.view.targetPoints, 5000);
      expect(host.line('match to'), startsWith('match to 5000 points, seed '));
      // The seats with no phone have the heuristic bot of the host.
      expect(
        [
          for (final holder in host.controller.view!.holders)
            holder is BotHolder ? holder.spec.botId : null,
        ],
        [null, null, 'heuristic', 'heuristic'],
      );
    });

    test('the bot of the own seat waits 1 s before each move', () async {
      await openTable([phone1]);
      host.controller.startMatch(LinkTestController.shortMatch);
      await pumpEventQueue();
      List<bool> decided() =>
          host.controller.view!.view.grandTichuDecided.sublist(0, 2);
      expect(decided(), [false, false]);
      await time.elapse(ms * 999);
      expect(decided(), [false, false]);
      await time.elapse(ms);
      expect(decided(), [true, true]);
    });

    for (final (state, problem, line) in [
      (
        HostingState.bluetoothOff,
        LinkTestProblem.bluetoothOff,
        'no table: Bluetooth is off',
      ),
      (
        HostingState.noPeripheralMode,
        LinkTestProblem.noPeripheralMode,
        'no table: this phone cannot advertise',
      ),
    ]) {
      test('${state.name}: the problem for the screen and a log line, no '
          'exception, no table', () async {
        host.peripheral.state = state;
        await host.controller.hostTable();
        expect(host.controller.role, LinkTestRole.none);
        expect(host.controller.problem, problem);
        expect(host.lines, contains(line));
        expect(host.peripheral.starts, 0);
        expect(host.screenOn, [true, false]);
        // The next try starts with no problem on the screen.
        host.peripheral.state = HostingState.ready;
        await host.controller.hostTable();
        expect(host.controller.role, LinkTestRole.host);
        expect(host.controller.problem, isNull);
      });
    }

    test('the player gives the app no Bluetooth permission: the problem '
        'and a log line', () async {
      host.central.permissionDenied = true;
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.none);
      expect(host.controller.problem, LinkTestProblem.noPermission);
      expect(
        host.lines,
        contains('no table: FakeBleFailure: permission denied'),
      );
      expect(host.peripheral.starts, 0);
    });

    test('an Android phone before the question about advertising: the '
        'start asks, and the table opens', () async {
      host.peripheral.state = HostingState.noPermission;
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.host);
      expect(host.peripheral.advertising, isNotNull);
    });

    test('the player says no to advertising: the start fails, and the '
        'problem is the permission', () async {
      host.peripheral
        ..state = HostingState.noPermission
        ..startFailure = const FakeBleFailure('advertise permission denied');
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.none);
      expect(host.controller.problem, LinkTestProblem.noPermission);
      expect(
        host.lines,
        contains('no table: FakeBleFailure: advertise permission denied'),
      );
    });

    test('the radio does not start: the problem and a log line, and the '
        'host link is closed', () async {
      host.peripheral.startFailure = const FakeBleFailure('no advertiser');
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.none);
      expect(host.controller.problem, LinkTestProblem.radioFailure);
      expect(host.lines, contains('no table: FakeBleFailure: no advertiser'));
      expect(host.peripheral.stops, 1);
      expect(host.screenOn, [true, false]);
    });

    test('an iPhone that does not know its Bluetooth state yet: the host '
        'asks again until it knows', () async {
      host.peripheral.state = HostingState.unknown;
      final opened = host.controller.hostTable();
      await time.elapse(ms * 250);
      expect(host.peripheral.starts, 0);
      host.peripheral.state = HostingState.bluetoothOff;
      await time.elapse(ms * 100);
      await opened;
      expect(host.controller.problem, LinkTestProblem.bluetoothOff);
      expect(time.pending, 0);
    });

    test('a phone that never tells its Bluetooth state: the host starts '
        'after 2 s', () async {
      host.peripheral.state = HostingState.unknown;
      final opened = host.controller.hostTable();
      await time.elapse(ms * 1999);
      expect(host.peripheral.starts, 0);
      await time.elapse(ms);
      await opened;
      expect(host.peripheral.starts, 1);
      expect(host.controller.role, LinkTestRole.host);
    });

    test('"Leave" closes the table: the joiners learn it, the advertising '
        'ends', () async {
      await openTable();
      await startMatch();
      await host.controller.leave();
      await pumpEventQueue();
      expect(host.controller.role, LinkTestRole.none);
      expect(host.controller.problem, isNull);
      expect(host.controller.view, isNull);
      expect(host.controller.seating, isNull);
      expect(host.peripheral.advertising, isNull);
      expect(host.lines, contains('left the table'));
      for (final phone in [phone1, phone2]) {
        expect(phone.controller.role, LinkTestRole.none);
        expect(phone.controller.problem, LinkTestProblem.tableEnded);
        expect(phone.lines, contains('the table is closed: endedByHost'));
        expect(phone.screenOn, [true, false]);
      }
      expect(time.pending, 0);
    });

    test('a second tap on a role button while a role runs does '
        'nothing', () async {
      await host.controller.hostTable();
      await host.controller.hostTable();
      await host.controller.findTables();
      expect(host.controller.role, LinkTestRole.host);
      expect(host.peripheral.starts, 1);
      expect(host.screenOn, [true]);
    });

    test('"Start" does nothing with no joiner and after the '
        'start', () async {
      await host.controller.hostTable();
      host.controller.startMatch(LinkTestController.shortMatch);
      expect(host.controller.view, isNull);
      await join(phone1);
      host.controller.startMatch(LinkTestController.shortMatch);
      final version = host.controller.view!.stateVersion;
      host.controller.startMatch(LinkTestController.longMatch);
      expect(host.controller.view!.stateVersion, version);
      expect(host.controller.view!.view.targetPoints, 250);
    });
  });

  group('E03-REQ-35 the joiner of the link test', () {
    test('"Join a table" lists the tables nearby, and a tap on one seats '
        'the phone', () async {
      await host.controller.hostTable();
      await phone1.controller.findTables();
      expect(phone1.controller.role, LinkTestRole.finder);
      expect(phone1.lines, contains('looking for tables'));
      await pumpEventQueue();
      expect(phone1.controller.tables, [
        (deviceId: 'host-phone', name: 'Phone aa'),
      ]);
      await phone1.controller.join(phone1.controller.tables.single);
      expect(phone1.controller.role, LinkTestRole.joiner);
      expect(phone1.central.scanning, isNull);
      expect(phone1.controller.tables, isEmpty);
      expect(phone1.controller.linked, isFalse);
      await pumpEventQueue();
      expect(phone1.controller.linked, isTrue);
      expect(phone1.controller.seat, 1);
      expect(phone1.controller.seating![1]!.name, 'Phone bbbb');
      expect(
        phone1.lines,
        contains('joining "Phone aa" (host-phone) as "Phone bbbb"'),
      );
      // The host shows the new player.
      expect(host.controller.seating![1]!.name, 'Phone bbbb');
      expect(host.controller.canStart, isTrue);
    });

    test('the bot of the joiner plays its seat by proposals', () async {
      await openTable([phone1]);
      await startMatch();
      // Seat 1 decided about its Grand Tichu: the move came from phone 1.
      expect(host.controller.view!.view.grandTichuDecided[1], isTrue);
      expect(host.controller.view!.holders[1], isA<HumanHolder>());
      expect(host.linesWith('seat 1: the stand-in bot'), isEmpty);
    });

    test('"Leave" closes the table joiner and returns to the start of the '
        'link test', () async {
      await openTable([phone1]);
      await phone1.controller.leave();
      await pumpEventQueue();
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.controller.problem, isNull);
      expect(phone1.controller.seating, isNull);
      expect(phone1.controller.seat, isNull);
      expect(phone1.controller.linked, isFalse);
      expect(phone1.lines, contains('left the table'));
      expect(phone1.central.calls.last, 'disconnect host-phone');
      // The seat is free again.
      expect(host.controller.seating!.emptySeats, [1, 2, 3]);
      // The link does not come back.
      await time.elapse(second * 30);
      expect(host.controller.seating!.emptySeats, [1, 2, 3]);
      expect(time.pending, 0);
      // The phone can join again.
      await join(phone1);
      expect(phone1.controller.seat, 1);
    });

    test('"Leave" in the list of the tables ends the scan', () async {
      await host.controller.hostTable();
      await phone1.controller.findTables();
      await pumpEventQueue();
      await phone1.controller.leave();
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.controller.tables, isEmpty);
      expect(phone1.central.scanning, isNull);
      expect(phone1.screenOn, [true, false]);
    });

    test('a refusal: the reason in the log and for the screen, and the '
        'phone does not ask again', () async {
      final phone3 = Phone(radio, time, 'phone-3', 'dddd000000000003');
      final phone4 = Phone(radio, time, 'phone-4', 'eeee000000000004');
      await openTable([phone1, phone2, phone3]);
      await join(phone4);
      expect(phone4.controller.role, LinkTestRole.none);
      expect(phone4.controller.problem, LinkTestProblem.tableFull);
      expect(phone4.lines, contains('the host refused this phone: tableFull'));
      expect(phone4.screenOn, [true, false]);
      await time.elapse(second * 30);
      expect(
        phone4.central.calls.where((call) => call.startsWith('connect')),
        hasLength(1),
      );
      expect(host.linesWith('joiner phone-4 refused'), hasLength(1));
    });

    test('a lost table: the reason in the log and for the '
        'screen', () async {
      await openTable([phone1]);
      await startMatch();
      host.peripheral.reachable = false;
      radio.breakConnection(phone1.central);
      await time.elapse(second * 59);
      expect(phone1.controller.role, LinkTestRole.joiner);
      expect(phone1.controller.linked, isFalse);
      await time.elapse(second);
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.controller.problem, LinkTestProblem.tableLost);
      expect(phone1.lines, contains('the table is closed: lost'));
      expect(phone1.screenOn, [true, false]);
      await host.controller.leave();
      expect(time.pending, 0);
    });

    test('no Bluetooth permission: the problem and a log line', () async {
      phone1.central.permissionDenied = true;
      await phone1.controller.findTables();
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.controller.problem, LinkTestProblem.noPermission);
      expect(
        phone1.lines,
        contains('no scan: FakeBleFailure: permission denied'),
      );
      expect(phone1.central.calls, isEmpty);
      expect(phone1.screenOn, [true, false]);
    });

    test('the scan does not start: the problem and a log line', () async {
      phone1.central.failScan = true;
      await phone1.controller.findTables();
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.controller.problem, LinkTestProblem.radioFailure);
      expect(
        phone1.lines,
        contains('no scan: FakeBleFailure: the scan does not start'),
      );
    });

    test('a tap on a table does nothing when the phone does not look for '
        'tables', () async {
      await host.controller.hostTable();
      await phone1.controller.join((deviceId: 'host-phone', name: 'x'));
      await pumpEventQueue();
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.central.calls, isEmpty);
    });
  });

  group('E03-REQ-36 the log of the link test', () {
    test('each line starts with the time of the clock', () async {
      await host.controller.hostTable();
      await time.elapse(ms * 1234);
      await join(phone1);
      expect(host.controller.log.first, startsWith('09:00:00.000 '));
      expect(phone1.controller.log.first, '09:00:01.234 looking for tables');
    });

    test('a connect: one line with the time to the link and one with the '
        'time to the seat', () async {
      await host.controller.hostTable();
      await phone1.controller.findTables();
      await pumpEventQueue();
      // The first try fails, and the scan of the next one takes 7 s.
      phone1.central.failOnce.add('subscribe');
      await phone1.controller.join(phone1.controller.tables.single);
      await time.elapse(second * 7);
      expect(phone1.lines, contains('link to the host after 7000 ms'));
      expect(phone1.lines, contains('seat 1 after 7000 ms'));
    });

    test('a table snapshot: at the joiner a line with its state version '
        'and its size, at the host a line with the delay to the receipt '
        'of each joiner', () async {
      await openTable();
      host.controller.startMatch(LinkTestController.shortMatch);
      await pumpEventQueue();
      final version = host.controller.view!.stateVersion;
      final sent = RegExp(
        '^snapshot $version: (\\d+) B, phone-1 after 0 ms, phone-2 after '
        '0 ms\$',
      ).firstMatch(host.line('snapshot $version:'));
      expect(sent, isNotNull);
      for (final phone in [phone1, phone2]) {
        expect(
          phone.line('snapshot $version '),
          'snapshot $version received: ${sent![1]} B',
        );
      }
    });

    test('a drop and a rejoin: a line for the drop, and one for the '
        'rejoin with the time it took', () async {
      await openTable();
      await startMatch();
      await time.elapse(ms * 300);
      radio.breakConnection(phone1.central);
      await pumpEventQueue();
      expect(phone1.lines.last, 'link to the host lost');
      expect(phone1.controller.linked, isFalse);
      expect(phone1.controller.role, LinkTestRole.joiner);
      // The pause before the next try.
      await time.elapse(second);
      expect(phone1.controller.linked, isTrue);
      expect(phone1.lines, contains('link to the host back after 1000 ms'));
      expect(
        phone1.line('rejoined'),
        'rejoined after 1000 ms: seat 1, state version '
        '${host.controller.view!.stateVersion}',
      );
      // The host has its lines too.
      expect(host.linesWith('seat 1: the link to its player ended'), [
        'seat 1: the link to its player ended at 2026-12-23T09:00:01.300Z',
      ]);
      expect(host.linesWith('seat 1: its player is back'), [
        'seat 1: its player is back at 2026-12-23T09:00:02.300Z',
      ]);
      // The match goes on with the player at its seat.
      final version = host.controller.view!.stateVersion;
      await time.elapse(second * 20);
      expect(host.controller.view!.stateVersion, greaterThan(version));
      expect(
        phone1.controller.view!.stateVersion,
        host.controller.view!.stateVersion,
      );
      expect(host.linesWith('seat 1: the stand-in bot'), isEmpty);
    });

    test('a link that breaks again before the rejoin: the time of the '
        'rejoin counts from the first break', () async {
      await openTable([phone1]);
      await startMatch();
      radio.breakConnection(phone1.central);
      await pumpEventQueue();
      // The link comes back and breaks again before the host has
      // answered.
      var again = true;
      phone1.controller.addListener(() {
        if (again && phone1.controller.linked) {
          again = false;
          radio.breakConnection(phone1.central);
        }
      });
      await time.elapse(second);
      expect(again, isFalse);
      expect(phone1.linesWith('rejoined'), isEmpty);
      expect(phone1.linesWith('link to the host lost'), hasLength(2));
      await time.elapse(second);
      expect(phone1.line('rejoined'), startsWith('rejoined after 2000 ms'));
    });

    test('a drop before the match: the link comes back, and the first '
        'table snapshot of the match is no rejoin', () async {
      await openTable([phone1]);
      radio.breakConnection(phone1.central);
      await time.elapse(second);
      expect(phone1.lines, contains('link to the host back after 1000 ms'));
      expect(phone1.controller.seat, 1);
      await startMatch();
      expect(phone1.linesWith('rejoined'), isEmpty);
      expect(phone1.controller.canReconnect, isTrue);
    });

    test('the short log: no line of a single snapshot, and the line about '
        'all snapshots so far at its end', () async {
      final single = RegExp(r'^\S+ snapshot \d');
      await openTable([phone1]);
      await startMatch();
      final log = host.controller.log;
      final short = host.controller.shortLog;
      expect(log.where(single.hasMatch), isNotEmpty);
      expect(short.sublist(0, short.length - 1), [
        for (final line in log)
          if (!single.hasMatch(line)) line,
      ]);
      expect(
        short.last,
        matches(
          RegExp(
            r'^\d\d:\d\d:\d\d\.\d\d\d snapshots sent: \d+, largest \d+ B, '
            r'longest delay \d+ ms$',
          ),
        ),
      );
      expect(phone1.controller.shortLog.last, contains('snapshots received: '));
      // "Leave" writes that line to the log.
      await host.controller.leave();
      expect(
        host.controller.shortLog.where((line) => line.contains('sent: ')),
        hasLength(1),
      );
    });

    test('an uncaught error is a log line, with the top of its stack', () {
      host.controller.logError(
        StateError('boom'),
        StackTrace.fromString(
          [for (var i = 0; i < 20; i++) '#$i f$i'].join('\n'),
        ),
      );
      expect(host.lines, [
        'uncaught error: Bad state: boom',
        for (var i = 0; i < 8; i++) '  #$i f$i',
      ]);
      host.controller.logError('no stack', null);
      expect(host.lines.last, 'uncaught error: no stack');
    });

    test('the log keeps its lines when the phone leaves', () async {
      await openTable([phone1]);
      final lines = phone1.controller.log.length;
      await phone1.controller.leave();
      expect(phone1.controller.log.length, lines + 1);
    });
  });

  group('E03-REQ-38 "Reconnect 20 times"', () {
    test('20 times: a break on purpose, the wait for the seat and the '
        'snapshot of the rejoin, a line with the time; then the '
        'summary', () async {
      await openTable();
      await startMatch();
      expect(phone1.controller.canReconnect, isTrue);
      expect(phone1.controller.reconnectRound, isNull);
      final run = phone1.controller.reconnect20Times();
      expect(phone1.controller.reconnectRound, 1);
      expect(phone1.controller.canReconnect, isFalse);
      // Round 3 finds the host only after some tries.
      await time.elapse(ms * 2500);
      expect(phone1.controller.reconnectRound, 3);
      host.peripheral.reachable = false;
      await time.elapse(second * 12);
      host.peripheral.reachable = true;
      await time.elapse(second * 60);
      await run;
      expect(
        phone1.linesWith('link to the host dropped on purpose'),
        hasLength(20),
      );
      final rounds = phone1.linesWith('reconnect ');
      expect(rounds, hasLength(20));
      expect(rounds[0], 'reconnect 1 of 20: 1000 ms');
      expect(rounds[1], 'reconnect 2 of 20: 1000 ms');
      expect(rounds[2], 'reconnect 3 of 20: 17000 ms');
      expect(rounds[19], 'reconnect 20 of 20: 1000 ms');
      expect(
        phone1.lines,
        contains(
          'reconnects: 20 of 20 worked, median 1000 ms, slowest 17000 ms',
        ),
      );
      expect(phone1.controller.reconnectRound, isNull);
      expect(phone1.controller.canReconnect, isTrue);
      // The phone is in the match as before.
      expect(phone1.controller.seat, 1);
      expect(
        phone1.controller.view!.stateVersion,
        host.controller.view!.stateVersion,
      );
      expect(host.linesWith('seat 1: its player is back'), hasLength(20));
    });

    test('a rejoin that takes more than 60 s counts as failed, and the '
        'run ends with its summary', () async {
      await openTable([phone1]);
      await startMatch();
      final run = phone1.controller.reconnect20Times();
      await time.elapse(ms * 2500);
      host.peripheral.reachable = false;
      await time.elapse(second * 59);
      expect(phone1.linesWith('reconnect 3'), isEmpty);
      await time.elapse(second);
      await run;
      expect(phone1.linesWith('reconnect '), [
        'reconnect 1 of 20: 1000 ms',
        'reconnect 2 of 20: 1000 ms',
        'reconnect 3 of 20: failed, no rejoin in 60 s',
      ]);
      expect(
        phone1.lines,
        contains('reconnects: 2 of 20 worked, median 1000 ms, slowest 1000 ms'),
      );
      expect(phone1.controller.reconnectRound, isNull);
    });

    test('the median of an even number of times is the mean of the 2 in '
        'the middle', () {
      const s = Duration(seconds: 1);
      expect(LinkTestController.median([s * 4, s, s * 2, s * 9]), s * 3);
      expect(LinkTestController.median([s * 4, s, s * 9]), s * 4);
    });

    test('the button waits for the match, and one run at a '
        'time', () async {
      await openTable([phone1]);
      expect(phone1.controller.canReconnect, isFalse);
      await phone1.controller.reconnect20Times();
      expect(phone1.linesWith('link to the host dropped'), isEmpty);
      expect(host.controller.canReconnect, isFalse);
      await startMatch();
      expect(host.controller.canReconnect, isFalse);
      final run = phone1.controller.reconnect20Times();
      await phone1.controller.reconnect20Times();
      await time.elapse(second * 30);
      await run;
      expect(phone1.linesWith('reconnects: '), hasLength(1));
    });

    test('"Leave" during the run ends it', () async {
      await openTable([phone1]);
      await startMatch();
      final run = phone1.controller.reconnect20Times();
      await time.elapse(ms * 2500);
      await phone1.controller.leave();
      await run;
      expect(phone1.controller.reconnectRound, isNull);
      expect(phone1.linesWith('reconnects: '), isEmpty);
      await host.controller.leave();
      expect(time.pending, 0);
    });
  });

  group('E03-REQ-34 the screen stays on', () {
    test('a host: the wake lock is on from "Host a table" to '
        '"Leave"', () async {
      expect(host.screenOn, isEmpty);
      await host.controller.hostTable();
      expect(host.screenOn, [true]);
      await join(phone1);
      await startMatch();
      expect(host.screenOn, [true]);
      await host.controller.leave();
      expect(host.screenOn, [true, false]);
    });

    test('a joiner: the wake lock is on from "Join a table" to '
        '"Leave"', () async {
      await host.controller.hostTable();
      await phone1.controller.findTables();
      expect(phone1.screenOn, [true]);
      await pumpEventQueue();
      await phone1.controller.join(phone1.controller.tables.single);
      await pumpEventQueue();
      expect(phone1.screenOn, [true]);
      await phone1.controller.leave();
      expect(phone1.screenOn, [true, false]);
    });

    test('"Leave" and a new role at once: the new role waits until the '
        'old one has closed, so the wake lock stays on and the table is '
        'advertised', () async {
      await openTable([phone1]);
      final gone = phone1.controller.leave();
      expect(phone1.controller.role, LinkTestRole.leaving);
      // A tap while the old role still closes does nothing.
      await phone1.controller.findTables();
      expect(phone1.controller.role, LinkTestRole.leaving);
      await phone1.controller.leave();
      await gone;
      expect(phone1.controller.role, LinkTestRole.none);
      expect(phone1.screenOn, [true, false]);

      final left = host.controller.leave();
      expect(host.controller.role, LinkTestRole.leaving);
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.leaving);
      await left;
      expect(host.controller.role, LinkTestRole.none);
      await host.controller.hostTable();
      expect(host.controller.role, LinkTestRole.host);
      expect(host.screenOn, [true, false, true]);
      expect(host.peripheral.advertising, isNotNull);
      await host.controller.leave();
    });

    test('a phone whose wake lock fails still runs the link test, with a '
        'log line', () async {
      final controller = LinkTestController(
        peripheral: radio.peripheral('phone-9'),
        central: radio.central('phone-9'),
        storage: MemoryStorage(),
        keepScreenOn: (on) async => throw const FakeBleFailure('no lock'),
        clock: time.now,
        createTimer: time.createTimer,
      );
      await controller.hostTable();
      expect(controller.role, LinkTestRole.host);
      expect(
        controller.log.first,
        '09:00:00.000 no wake lock: FakeBleFailure: no lock',
      );
    });
  });

  group('the player of the link test', () {
    LinkTestController controllerOn(MemoryStorage storage, String deviceId) =>
        LinkTestController(
          peripheral: radio.peripheral(deviceId),
          central: radio.central(deviceId),
          storage: storage,
          keepScreenOn: (on) async {},
          clock: time.now,
          createTimer: time.createTimer,
        );

    test('the app makes the player id one time and stores it; the name is '
        '"Phone" and the first 4 characters of the id', () async {
      final storage = MemoryStorage();
      final first = controllerOn(storage, 'phone-8');
      await first.hostTable();
      final id = storedPlayer(storage)!.id;
      expect(id, matches(RegExp(r'^[0-9a-f]{16}$')));
      expect(first.seating![0]!.id, id);
      expect(first.seating![0]!.name, 'Phone ${id.substring(0, 4)}');
      await first.leave();
      // The next start of the app has the same player.
      final second = controllerOn(storage, 'phone-9');
      await second.hostTable();
      expect(second.seating![0]!.id, id);
      expect(storedPlayer(storage)?.id, id);
      // Another phone has another id.
      final otherStorage = MemoryStorage();
      await controllerOn(otherStorage, 'phone-7').hostTable();
      expect(storedPlayer(otherStorage)?.id, isNot(id));
    });

    test('a stored value that is no player id is replaced', () async {
      final storage = MemoryStorage({playerRecordKey: playerText('ab')});
      final controller = controllerOn(storage, 'phone-8');
      await controller.hostTable();
      expect(storedPlayer(storage)?.id, matches(RegExp(r'^[0-9a-f]{16}$')));
      expect(controller.seating![0]!.id, storedPlayer(storage)?.id);
    });
  });

  group('the bot of the own seat', () {
    SeatBot botOn(FakeGameSession session, List<String> log) =>
        SeatBot(session, createTimer: time.createTimer, log: log.add);

    test('a move that the table rejects is a log line, and the bot moves '
        'again after its pause', () async {
      final session = FakeGameSession(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      )..answer = (_) => RejectReason.notYourTurn;
      final log = <String>[];
      final bot = botOn(session, log);
      await time.elapse(second);
      expect(session.sent, hasLength(1));
      expect(log, ['move rejected: notYourTurn']);
      await time.elapse(second);
      expect(session.sent, hasLength(2));
      bot.stop();
      expect(time.pending, 0);
    });

    test('the bot sends no move when the seat need not act any more after '
        'the pause', () async {
      final session = FakeGameSession(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      );
      botOn(session, []);
      session.publish(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 1)),
      );
      await time.elapse(second);
      expect(session.sent, isEmpty);
      // The next turn of the seat.
      session.publish(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      );
      await time.elapse(ms * 999);
      expect(session.sent, isEmpty);
      await time.elapse(ms);
      expect(session.sent, hasLength(1));
    });

    test('a stopped bot sends nothing', () async {
      final session = FakeGameSession(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      );
      botOn(session, []).stop();
      await time.elapse(second * 5);
      expect(session.sent, isEmpty);
      session.publish(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      );
      await time.elapse(second * 5);
      expect(session.sent, isEmpty);
    });

    test('a session that has failed gets no move', () async {
      final session = FakeGameSession(
        sessionView(seatView(phase: Phase.playing, hand: '2j 3s', turn: 0)),
      );
      botOn(session, []);
      session.fail(StateError('a bug'));
      await time.elapse(second * 5);
      expect(session.sent, isEmpty);
    });
  });
}
