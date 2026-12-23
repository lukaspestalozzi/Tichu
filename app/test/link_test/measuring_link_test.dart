import 'dart:async';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:tichu_app/link_test/measuring_link.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_time.dart';

/// The bytes of a table snapshot with [stateVersion].
Uint8List snapshotBytes(int stateVersion) => SnapshotMessage(
  TableSnapshot(
    stateVersion: stateVersion,
    state: newGame(const MatchSetup(seed: 1)),
    holders: const [
      HumanHolder('Host'),
      HumanHolder('Player 1'),
      BotHolder(BotSpec(botId: RandomBot.id, seed: 2)),
      BotHolder(BotSpec(botId: RandomBot.id, seed: 3)),
    ],
  ),
).toBytes();

/// What an end of a link reports: its events as text and the bytes of its
/// messages.
class Seen {
  Seen(Link link) {
    link.events.listen((event) {
      events.add('$event');
      if (event is MessageReceived) messages.add(event.message);
    }, onDone: () => done = true);
  }

  final events = <String>[];
  final messages = <Uint8List>[];
  bool done = false;
}

/// A link with no peer: a send fails, as on a link that has just broken.
class BrokenLink implements Link {
  final controller = StreamController<LinkEvent>(sync: true);

  @override
  Stream<LinkEvent> get events => controller.stream;

  @override
  Set<String> get peers => const {};

  @override
  Future<void> send(String peerId, Uint8List message) =>
      Future.error(StateError('$peerId is not connected'));

  @override
  Future<void> disconnect(String peerId) async {}

  @override
  Future<void> close() => controller.close();
}

const ms = Duration(milliseconds: 1);

void main() {
  late FakeTime time;
  late MemoryLink memory;
  late List<String> log;

  setUp(() {
    time = FakeTime();
    memory = MemoryLink();
    log = [];
  });

  group('E03-REQ-36 at the end of a joiner', () {
    late MeasuringLink link;
    late Seen joiner;
    late Seen host;
    late List<int> versions;

    setUp(() async {
      versions = [];
      link = MeasuringLink(
        memory.join('phone-1'),
        clock: time.now,
        log: log.add,
        onSnapshot: versions.add,
      );
      joiner = Seen(link);
      host = Seen(memory);
      await pumpEventQueue();
    });

    test('a table snapshot: a log line with its state version and its size, '
        'a receipt to the host, and the snapshot for the table '
        'joiner', () async {
      final bytes = snapshotBytes(12);
      await memory.send('phone-1', bytes);
      await pumpEventQueue();
      expect(joiner.events, [
        'PeerConnected(host)',
        'MessageReceived(host, ${bytes.length} bytes)',
      ]);
      expect(joiner.messages.single, bytes);
      expect(log, ['snapshot 12 received: ${bytes.length} B']);
      expect(versions, [12]);
      // The receipt: the byte 0, which no table message starts with, and
      // the state version.
      expect(host.messages.single, [0, 0, 0, 0, 12]);
      expect(
        () => TableMessage.fromBytes(host.messages.single),
        throwsFormatException,
      );
    });

    test('a state version above 255 fits in the receipt', () async {
      await memory.send('phone-1', snapshotBytes(70000));
      await pumpEventQueue();
      expect(host.messages.single, [0, 0, 1, 0x11, 0x70]);
    });

    test('another message of the host goes to the table joiner with no log '
        'line and no receipt', () async {
      final seating = SeatingMessage(Seating.empty, yourSeat: null).toBytes();
      await memory.send('phone-1', seating);
      await memory.send('phone-1', Uint8List.fromList([1, 2, 3]));
      await pumpEventQueue();
      expect(joiner.messages, [
        seating,
        [1, 2, 3],
      ]);
      expect(log, isEmpty);
      expect(host.messages, isEmpty);
      expect(versions, isEmpty);
    });

    test('the messages of the table joiner go to the host as they '
        'are', () async {
      final hello = const Hello(playerId: 'p', playerName: 'P').toBytes();
      await link.send('host', hello);
      await pumpEventQueue();
      expect(host.messages.single, hello);
      expect(link.peers, {'host'});
      expect(link.summary, isNull);
    });

    test('the summary has the number of snapshots and the largest '
        'one', () async {
      final bytes = snapshotBytes(1);
      await memory.send('phone-1', bytes);
      await memory.send('phone-1', snapshotBytes(2));
      await pumpEventQueue();
      expect(link.summary, 'snapshots received: 2, largest ${bytes.length} B');
    });

    test('close closes the link, and the events end', () async {
      await link.close();
      await pumpEventQueue();
      expect(joiner.done, isTrue);
      expect(host.events, [
        'PeerConnected(phone-1)',
        'PeerDisconnected(phone-1)',
      ]);
    });
  });

  test('E03-REQ-36 a snapshot arrives in the moment in which the link '
      'breaks: the table joiner gets it, and the receipt that does not go '
      'out is a log line', () async {
    final broken = BrokenLink();
    final seen = Seen(MeasuringLink(broken, clock: time.now, log: log.add));
    final bytes = snapshotBytes(1);
    broken.controller.add(MessageReceived('host', bytes));
    await pumpEventQueue();
    expect(seen.messages.single, bytes);
    expect(log, [
      'snapshot 1 received: ${bytes.length} B',
      'no receipt for snapshot 1: Bad state: host is not connected',
    ]);
  });

  group('E03-REQ-36 at the end of the host', () {
    late MeasuringLink link;
    late Seen host;
    late Link phone1;
    late Link phone2;
    late Seen seen1;

    setUp(() async {
      link = MeasuringLink(memory, clock: time.now, log: log.add);
      host = Seen(link);
      phone1 = memory.join('phone-1');
      phone2 = memory.join('phone-2');
      seen1 = Seen(phone1);
      Seen(phone2);
      await pumpEventQueue();
    });

    Uint8List receipt(int version) =>
        Uint8List.fromList([0, 0, 0, version >> 8, version & 0xff]);

    test('a snapshot to one joiner: the line comes with the receipt and has '
        'the state version, the size and the delay', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await pumpEventQueue();
      expect(seen1.messages.single, bytes);
      expect(log, isEmpty);
      await time.elapse(ms * 120);
      await phone1.send('host', receipt(3));
      await pumpEventQueue();
      expect(log, ['snapshot 3: ${bytes.length} B, phone-1 after 120 ms']);
      // The table host never sees a receipt.
      expect(host.events, ['PeerConnected(phone-1)', 'PeerConnected(phone-2)']);
    });

    test('a snapshot to 2 joiners: one line with the delay of each '
        'one', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await link.send('phone-2', bytes);
      await time.elapse(ms * 120);
      await phone2.send('host', receipt(3));
      await time.elapse(ms * 180);
      expect(log, isEmpty);
      await phone1.send('host', receipt(3));
      await pumpEventQueue();
      expect(log, [
        'snapshot 3: ${bytes.length} B, phone-2 after 120 ms, '
            'phone-1 after 300 ms',
      ]);
    });

    test('the receipts of 2 snapshots come in the other order: each line '
        'has its own delay', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await time.elapse(ms * 50);
      await link.send('phone-1', snapshotBytes(4));
      await time.elapse(ms * 50);
      await phone1.send('host', receipt(4));
      await phone1.send('host', receipt(3));
      await pumpEventQueue();
      expect(log, [
        'snapshot 4: ${bytes.length} B, phone-1 after 50 ms',
        'snapshot 3: ${bytes.length} B, phone-1 after 100 ms',
      ]);
    });

    test('a joiner is gone before its receipt: the line says so', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await link.send('phone-2', bytes);
      await time.elapse(ms * 10);
      await phone1.send('host', receipt(3));
      memory.drop('phone-2');
      await pumpEventQueue();
      expect(log, [
        'snapshot 3: ${bytes.length} B, phone-1 after 10 ms, phone-2 gone',
      ]);
      expect(host.events.last, 'PeerDisconnected(phone-2)');
    });

    test('the host ends the link to a joiner before its receipt: the line '
        'says that the joiner is gone', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await link.disconnect('phone-1');
      expect(log, ['snapshot 3: ${bytes.length} B, phone-1 gone']);
      expect(
        link.summary,
        'snapshots sent: 1, largest ${bytes.length} B, no receipt',
      );
    });

    test('a snapshot to a joiner that is not connected: the StateError of '
        'the link, and the line says that the joiner is gone', () async {
      final bytes = snapshotBytes(3);
      await expectLater(link.send('nobody', bytes), throwsStateError);
      expect(log, ['snapshot 3: ${bytes.length} B, nobody gone']);
    });

    test('a receipt for no snapshot that waits is dropped', () async {
      await phone1.send('host', receipt(9));
      await pumpEventQueue();
      expect(log, isEmpty);
      expect(host.messages, isEmpty);
    });

    test('another message of a joiner goes to the table host, also one '
        'that no table message is', () async {
      final hello = const Hello(playerId: 'p', playerName: 'P').toBytes();
      await phone1.send('host', hello);
      await phone1.send('host', Uint8List.fromList([0, 1]));
      await phone1.send('host', Uint8List(0));
      await pumpEventQueue();
      expect(host.messages, [
        hello,
        [0, 1],
        Uint8List(0),
      ]);
    });

    test('another message to a joiner has no log line', () async {
      await link.send('phone-1', const TableEnded().toBytes());
      await pumpEventQueue();
      expect(log, isEmpty);
      expect(link.summary, isNull);
    });

    test('the summary has the number of snapshots, the largest one and the '
        'longest delay', () async {
      final bytes = snapshotBytes(3);
      await link.send('phone-1', bytes);
      await link.send('phone-1', snapshotBytes(4));
      await time.elapse(ms * 70);
      await phone1.send('host', receipt(3));
      await time.elapse(ms * 30);
      await phone1.send('host', receipt(4));
      await pumpEventQueue();
      expect(
        link.summary,
        'snapshots sent: 2, largest ${bytes.length} B, longest delay 100 ms',
      );
    });

    test('disconnect and peers are those of the link', () async {
      expect(link.peers, {'phone-1', 'phone-2'});
      await link.disconnect('phone-1');
      expect(link.peers, {'phone-2'});
      await pumpEventQueue();
      expect(seen1.events.last, 'PeerDisconnected(host)');
    });
  });

  test('a table host and a table joiner on measuring links: the table sees '
      'no receipt, and each snapshot has its line', () async {
    final hostLog = <String>[];
    final host = TableHost(
      link: MeasuringLink(memory, clock: time.now, log: hostLog.add),
      playerId: 'p0',
      playerName: 'Host',
      log: hostLog.add,
    );
    final joiner = TableJoiner(
      link: MeasuringLink(
        memory.join('phone-1'),
        clock: time.now,
        log: log.add,
      ),
      playerId: 'p1',
      playerName: 'Player 1',
      createTimer: time.createTimer,
    );
    await pumpEventQueue();
    host.start(
      setup: const MatchSetup(seed: 1),
      bots: const {
        2: BotSpec(botId: RandomBot.id, seed: 2),
        3: BotSpec(botId: RandomBot.id, seed: 3),
      },
      createTimer: time.createTimer,
    );
    await pumpEventQueue();
    expect(joiner.session, isNotNull);
    expect(joiner.failure, isNull);
    expect(host.seating.emptySeats, [2, 3]);
    final version = host.snapshot!.stateVersion;
    expect(log.last, startsWith('snapshot $version received: '));
    expect(
      hostLog.where((line) => line.startsWith('snapshot ')).last,
      matches(RegExp('^snapshot $version: \\d+ B, phone-1 after 0 ms\$')),
    );
    expect(hostLog.where((line) => line.contains('closed')), isEmpty);
    await joiner.close();
    await host.close();
  });
}
