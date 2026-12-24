import 'dart:async';
import 'dart:ui';

import 'package:flutter/services.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/link_test/link_test_controller.dart';
import 'package:tichu_app/link_test/link_test_screen.dart';
import 'package:tichu_app/storage.dart';

import '../ble/fake_ble.dart';
import '../support.dart';

const second = Duration(seconds: 1);

/// Lets [time] pass, and then lets the phones of the test work until they
/// wait for a timer.
///
/// The fake radio answers in microtasks, which a pump runs. The end of a
/// stream subscription is a future of the root zone, which completes only
/// in real async: so each step is a turn of the real event loop and a
/// pump. A test of the screen never awaits a future of a controller, which
/// would not complete without these steps.
Future<void> settle(WidgetTester tester, [Duration? time]) async {
  if (time != null) await tester.pump(time);
  for (var i = 0; i < 4; i++) {
    await tester.runAsync(() => Future<void>.delayed(Duration.zero));
    await tester.pump();
  }
}

/// Another phone of the table: a controller with no screen. Its timers are
/// those of the test, like the timers of the screen.
class OtherPhone {
  OtherPhone(FakeRadio radio, String deviceId, String playerId) {
    peripheral = radio.peripheral(deviceId);
    controller = LinkTestController(
      peripheral: peripheral,
      central: radio.central(deviceId),
      storage: MemoryStorage({playerRecordKey: playerText(playerId)}),
      keepScreenOn: (on) async {},
    );
  }

  late final FakePeripheralPort peripheral;
  late final LinkTestController controller;

  Future<void> host(WidgetTester tester) async {
    unawaited(controller.hostTable());
    await settle(tester);
  }

  /// Joins the one table nearby.
  Future<void> join(WidgetTester tester) async {
    unawaited(controller.findTables());
    await settle(tester);
    unawaited(controller.join(controller.tables.single));
    await settle(tester);
  }

  Future<void> leave(WidgetTester tester) async {
    unawaited(controller.leave());
    await settle(tester);
  }
}

void main() {
  late FakeRadio radio;
  late FakePeripheralPort peripheral;
  late FakeCentralPort central;
  late List<bool> screenOn;
  late BluetoothParts parts;

  setUp(() {
    radio = FakeRadio();
    peripheral = radio.peripheral('this-phone');
    central = radio.central('this-phone');
    screenOn = [];
    parts = BluetoothParts(
      peripheral: peripheral,
      central: central,
      keepScreenOn: (on) async => screenOn.add(on),
    );
  });

  /// Shows the link test of the phone of the test.
  Future<void> pumpLinkTest(
    WidgetTester tester, {
    Locale locale = const Locale('en'),
    Size size = phoneSize,
  }) async {
    tester.view.physicalSize = size;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    await tester.pumpWidget(
      MaterialApp(
        locale: locale,
        localizationsDelegates: AppLocalizations.localizationsDelegates,
        supportedLocales: AppLocalizations.supportedLocales,
        home: LinkTestScreen(
          parts: parts,
          storage: MemoryStorage({
            playerRecordKey: playerText('aaaa000000000000'),
          }),
        ),
      ),
    );
  }

  Future<void> tap(WidgetTester tester, String key) async {
    await tester.tap(byKey(key));
    await settle(tester);
  }

  /// The lines of the log that the screen shows, newest first.
  List<String> shownLog(WidgetTester tester) => [
    for (final text in tester.widgetList<Text>(
      find.descendant(of: byKey('link-log'), matching: find.byType(Text)),
    ))
      text.data!,
  ];

  /// True when the screen shows a log line that ends with [end].
  bool logShows(WidgetTester tester, String end) =>
      shownLog(tester).any((line) => line.endsWith(end));

  bool enabled(WidgetTester tester, String key) =>
      tester.widget<ButtonStyleButton>(byKey(key)).onPressed != null;

  testWidgets('the start of the link test: the 2 role buttons and "Copy '
      'log"', (tester) async {
    await pumpLinkTest(tester);
    expect(find.text('Link test'), findsOneWidget);
    expect(find.text('Host a table'), findsOneWidget);
    expect(find.text('Join a table'), findsOneWidget);
    expect(find.text('Copy log'), findsOneWidget);
    expect(byKey('link-leave'), findsNothing);
    expect(byKey('link-problem'), findsNothing);
    expect(screenOn, isEmpty);
  });

  testWidgets('E03-REQ-35 a host: "Host a table", a joiner joins, "Start" '
      'with the short length, the match runs, "Leave"', (tester) async {
    await pumpLinkTest(tester);
    await tap(tester, 'link-host');
    expect(byKey('link-host'), findsNothing);
    expect(textOf(tester, 'link-seat-0'), 'Seat 0: Phone aaaa (this phone)');
    expect(textOf(tester, 'link-seat-1'), 'Seat 1: empty');
    expect(peripheral.advertising!.name, 'Phone aa');
    expect(screenOn, [true]);
    expect(enabled(tester, 'link-start-250'), isFalse);
    expect(enabled(tester, 'link-start-5000'), isFalse);
    expect(find.text('Start: 250 points'), findsOneWidget);
    expect(find.text('Start: 5000 points'), findsOneWidget);
    expect(logShows(tester, 'hosting the table "Phone aaaa"'), isTrue);

    final other = OtherPhone(radio, 'phone-1', 'bbbb000000000001');
    await other.join(tester);
    expect(textOf(tester, 'link-seat-1'), 'Seat 1: Phone bbbb');
    expect(enabled(tester, 'link-start-5000'), isTrue);
    expect(byKey('link-match'), findsNothing);

    await tap(tester, 'link-start-250');
    expect(byKey('link-start-250'), findsNothing);
    expect(byKey('link-start-5000'), findsNothing);
    final atStart = textOf(tester, 'link-match');
    expect(atStart, matches(RegExp(r'^State version \d+, score 0 : 0$')));
    expect(other.controller.view!.view.targetPoints, 250);
    // The bots of both phones play.
    for (var i = 0; i < 5; i++) {
      await settle(tester, second);
    }
    expect(textOf(tester, 'link-match'), isNot(atStart));
    expect(
      other.controller.view!.stateVersion,
      greaterThan(int.parse(atStart.split(RegExp('[ ,]'))[2])),
    );
    expect(byKey('link-reconnect'), findsNothing);
    expect(byKey('link-match-ended'), findsNothing);

    await tap(tester, 'link-leave');
    expect(find.text('Host a table'), findsOneWidget);
    expect(byKey('link-seat-0'), findsNothing);
    expect(byKey('link-match'), findsNothing);
    expect(byKey('link-problem'), findsNothing);
    expect(peripheral.advertising, isNull);
    expect(screenOn, [true, false]);
    // The log is still there.
    expect(logShows(tester, 'left the table'), isTrue);
    expect(other.controller.problem, LinkTestProblem.tableEnded);
  });

  testWidgets('E03-REQ-35 Bluetooth is off: a text on the screen and a log '
      'line, no exception', (tester) async {
    peripheral.state = HostingState.bluetoothOff;
    await pumpLinkTest(tester);
    await tap(tester, 'link-host');
    expect(textOf(tester, 'link-problem'), 'Bluetooth is off.');
    expect(logShows(tester, 'no table: Bluetooth is off'), isTrue);
    expect(find.text('Host a table'), findsOneWidget);
    expect(tester.takeException(), isNull);
  });

  testWidgets('E03-REQ-35 no peripheral mode: a text on the screen and a '
      'log line, no exception', (tester) async {
    peripheral.state = HostingState.noPeripheralMode;
    await pumpLinkTest(tester);
    await tap(tester, 'link-host');
    expect(
      textOf(tester, 'link-problem'),
      'This phone cannot host a table: it cannot advertise over Bluetooth.',
    );
    expect(logShows(tester, 'no table: this phone cannot advertise'), isTrue);
    expect(tester.takeException(), isNull);
  });

  testWidgets('E03-REQ-35 a joiner: "Join a table", a tap on the table, '
      'the match, "Reconnect 20 times", "Leave"', (tester) async {
    final host = OtherPhone(radio, 'host-phone', 'bbbb000000000001');
    await host.host(tester);
    await pumpLinkTest(tester);
    await tap(tester, 'link-join');
    expect(find.text('Tables nearby'), findsOneWidget);
    expect(find.text('Phone bb (host-phone)'), findsOneWidget);
    expect(byKey('link-no-tables'), findsNothing);
    expect(screenOn, [true]);

    await tap(tester, 'link-table-host-phone');
    expect(find.text('Tables nearby'), findsNothing);
    expect(textOf(tester, 'link-status'), 'Linked to the host.');
    expect(textOf(tester, 'link-seat-0'), 'Seat 0: Phone bbbb');
    expect(textOf(tester, 'link-seat-1'), 'Seat 1: Phone aaaa (this phone)');
    expect(byKey('link-reconnect'), findsNothing);
    expect(byKey('link-start-250'), findsNothing);

    host.controller.startMatch(LinkTestController.shortMatch);
    await settle(tester);
    expect(
      textOf(tester, 'link-match'),
      matches(RegExp(r'^State version \d+, score 0 : 0$')),
    );
    expect(find.text('Reconnect 20 times'), findsOneWidget);
    expect(enabled(tester, 'link-reconnect'), isTrue);

    await tap(tester, 'link-reconnect');
    expect(find.text('Reconnect 1 of 20'), findsOneWidget);
    expect(enabled(tester, 'link-reconnect'), isFalse);
    expect(textOf(tester, 'link-status'), startsWith('No link to the host.'));
    await settle(tester, second);
    expect(find.text('Reconnect 2 of 20'), findsOneWidget);
    for (var i = 0; i < 20; i++) {
      await settle(tester, second);
    }
    expect(find.text('Reconnect 20 times'), findsOneWidget);
    expect(enabled(tester, 'link-reconnect'), isTrue);
    expect(textOf(tester, 'link-status'), 'Linked to the host.');
    // The clock of the screen is the real one: the times are short.
    final summary = RegExp(
      r' reconnects: 20 of 20 worked, median \d+ ms, slowest \d+ ms$',
    );
    expect(shownLog(tester).where(summary.hasMatch), hasLength(1));

    await tap(tester, 'link-leave');
    expect(find.text('Join a table'), findsOneWidget);
    expect(byKey('link-status'), findsNothing);
    expect(screenOn, [true, false]);
    await host.leave(tester);
  });

  testWidgets('E03-REQ-35 the host closes the table: the reason is on the '
      'screen of the joiner and in its log', (tester) async {
    final host = OtherPhone(radio, 'host-phone', 'bbbb000000000001');
    await host.host(tester);
    await pumpLinkTest(tester);
    await tap(tester, 'link-join');
    await tap(tester, 'link-table-host-phone');
    await host.leave(tester);
    expect(textOf(tester, 'link-problem'), 'The host closed the table.');
    expect(logShows(tester, 'the table is closed: endedByHost'), isTrue);
    expect(find.text('Join a table'), findsOneWidget);
    // The next role starts with no problem on the screen.
    await tap(tester, 'link-join');
    expect(byKey('link-problem'), findsNothing);
    expect(textOf(tester, 'link-no-tables'), 'No table found yet.');
    await tap(tester, 'link-leave');
  });

  testWidgets('E03-REQ-32 a table with no name in its advertisement has a '
      'text in place of the name', (tester) async {
    final host = OtherPhone(radio, 'host-phone', 'bbbb000000000001');
    await host.host(tester);
    host.peripheral.advertising = (serviceId: tableServiceId, name: '');
    await pumpLinkTest(tester);
    await tap(tester, 'link-join');
    expect(find.text('no name (host-phone)'), findsOneWidget);
    await tap(tester, 'link-leave');
    await host.leave(tester);
  });

  testWidgets('E03-REQ-36 "Copy log" puts all lines of the log on the '
      'clipboard', (tester) async {
    String? clipboard;
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
      SystemChannels.platform,
      (call) async {
        if (call.method == 'Clipboard.setData') {
          clipboard = (call.arguments as Map)['text'] as String;
        }
        return null;
      },
    );
    addTearDown(
      () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        null,
      ),
    );
    await pumpLinkTest(tester);
    await tap(tester, 'link-host');
    final other = OtherPhone(radio, 'phone-1', 'bbbb000000000001');
    await other.join(tester);
    await tap(tester, 'link-start-250');
    for (var i = 0; i < 30; i++) {
      await settle(tester, second);
    }
    await tap(tester, 'link-copy-log');
    final lines = clipboard!.split('\n');
    // More lines than the screen shows at one time.
    expect(lines.length, greaterThan(shownLog(tester).length));
    expect(lines.length, greaterThan(40));
    expect(lines.first, endsWith('hosting the table "Phone aaaa"'));
    expect(lines.last, shownLog(tester).first);
    expect(lines.where((line) => line.contains(' snapshot ')), isNotEmpty);
    for (final line in lines) {
      expect(line, matches(RegExp(r'^\d\d:\d\d:\d\d\.\d\d\d \S')));
    }
    await tap(tester, 'link-leave');
  });

  testWidgets('E03-REQ-36 "Copy log" says how many lines it copied, and '
      '"Copy short log" leaves out the lines of single snapshots', (
    tester,
  ) async {
    String? clipboard;
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
      SystemChannels.platform,
      (call) async {
        if (call.method == 'Clipboard.setData') {
          clipboard = (call.arguments as Map)['text'] as String;
        }
        return null;
      },
    );
    addTearDown(
      () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        null,
      ),
    );
    await pumpLinkTest(tester);
    expect(byKey('link-copy-result'), findsNothing);
    await tap(tester, 'link-host');
    final other = OtherPhone(radio, 'phone-1', 'bbbb000000000001');
    await other.join(tester);
    await tap(tester, 'link-start-250');
    for (var i = 0; i < 10; i++) {
      await settle(tester, second);
    }
    await tap(tester, 'link-copy-log');
    final all = clipboard!.split('\n');
    expect(
      tester.widget<Text>(byKey('link-copy-result')).data,
      'Copied: ${all.length} lines',
    );
    await tap(tester, 'link-copy-short-log');
    final short = clipboard!.split('\n');
    expect(
      tester.widget<Text>(byKey('link-copy-result')).data,
      'Copied: ${short.length} lines',
    );
    expect(short.length, lessThan(all.length));
    expect(short.where((line) => line.contains(' snapshot ')), isEmpty);
    expect(short.last, contains('snapshots sent: '));
    await tap(tester, 'link-leave');
  });

  testWidgets('E03-REQ-36 a clipboard that refuses the log: the screen says '
      'so, and the log has the reason', (tester) async {
    tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
      SystemChannels.platform,
      (call) async {
        if (call.method == 'Clipboard.setData') {
          throw PlatformException(code: 'error', message: 'too large');
        }
        return null;
      },
    );
    addTearDown(
      () => tester.binding.defaultBinaryMessenger.setMockMethodCallHandler(
        SystemChannels.platform,
        null,
      ),
    );
    await pumpLinkTest(tester);
    await tap(tester, 'link-copy-log');
    expect(
      tester.widget<Text>(byKey('link-copy-result')).data,
      'Not copied: the phone refused it. Try the short log.',
    );
    expect(shownLog(tester).first, contains('log not copied: '));
    expect(shownLog(tester).first, contains('too large'));
  });

  testWidgets('an uncaught error while the link test is open goes to its '
      'log, and the handler of before is back after the screen', (
    tester,
  ) async {
    final old = PlatformDispatcher.instance.onError;
    final seen = <Object>[];
    bool before(Object error, StackTrace stack) {
      seen.add(error);
      return true;
    }

    PlatformDispatcher.instance.onError = before;
    addTearDown(() => PlatformDispatcher.instance.onError = old);
    await pumpLinkTest(tester);
    final handled = PlatformDispatcher.instance.onError!(
      StateError('boom'),
      StackTrace.fromString('#0 here'),
    );
    await tester.pump();
    // The handler of before still gets the error and decides.
    expect(handled, isTrue);
    expect(seen, hasLength(1));
    expect(
      shownLog(tester),
      containsAllInOrder([
        endsWith('   #0 here'),
        endsWith(' uncaught error: Bad state: boom'),
      ]),
    );
    await tester.pumpWidget(const SizedBox());
    expect(PlatformDispatcher.instance.onError, same(before));
  });

  testWidgets('E03-REQ-34 no way back while a role runs: the phone leaves '
      'the table first, and then the wake lock is off', (tester) async {
    await tester.pumpWidget(
      TichuApp(
        storage: MemoryStorage(),
        locale: const Locale('en'),
        bluetooth: parts,
      ),
    );
    await tester.pumpAndSettle();
    await tester.tap(byKey('link-test'));
    await tester.pumpAndSettle();
    await tap(tester, 'link-host');
    expect(screenOn, [true]);
    // Neither the arrow nor the back gesture of the phone leaves the
    // screen: the table and the log would be gone.
    expect(
      tester.widget<IconButton>(byKey('link-test-back')).onPressed,
      isNull,
    );
    await tester.binding.handlePopRoute();
    await tester.pumpAndSettle();
    expect(byKey('link-leave'), findsOneWidget);
    expect(peripheral.advertising, isNotNull);
    await tap(tester, 'link-leave');
    expect(screenOn, [true, false]);
    expect(peripheral.advertising, isNull);
    await tester.tap(byKey('link-test-back'));
    await tester.pumpAndSettle();
    expect(byKey('new-match'), findsOneWidget);
  });

  testWidgets('E03-REQ-34 a screen that goes away with a role ends the '
      'role: the wake lock goes off and the table closes', (tester) async {
    await pumpLinkTest(tester);
    await tap(tester, 'link-host');
    expect(screenOn, [true]);
    expect(peripheral.advertising, isNotNull);
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    expect(screenOn, [true, false]);
    expect(peripheral.advertising, isNull);
  });

  group('the entry on the home screen', () {
    testWidgets('"Link test" opens the link test, and "Back" returns', (
      tester,
    ) async {
      await tester.pumpWidget(
        TichuApp(
          storage: MemoryStorage(),
          locale: const Locale('en'),
          bluetooth: parts,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Link test'), findsOneWidget);
      await tester.tap(byKey('link-test'));
      await tester.pumpAndSettle();
      expect(find.byType(LinkTestScreen), findsOneWidget);
      expect(find.text('Host a table'), findsOneWidget);
      await tester.tap(byKey('link-test-back'));
      await tester.pumpAndSettle();
      expect(find.byType(LinkTestScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
    });

    testWidgets('the link test uses the storage of the app for the player '
        'id', (tester) async {
      final storage = MemoryStorage({
        playerRecordKey: playerText('cccc000000000002'),
      });
      await tester.pumpWidget(
        TichuApp(
          storage: storage,
          locale: const Locale('en'),
          bluetooth: parts,
        ),
      );
      await tester.pumpAndSettle();
      await tester.tap(byKey('link-test'));
      await tester.pumpAndSettle();
      await tap(tester, 'link-host');
      expect(textOf(tester, 'link-seat-0'), 'Seat 0: Phone cccc (this phone)');
      await tap(tester, 'link-leave');
    });

    testWidgets('an app with no link test has no entry', (tester) async {
      await tester.pumpWidget(
        TichuApp(storage: MemoryStorage(), locale: const Locale('en')),
      );
      await tester.pumpAndSettle();
      expect(byKey('link-test'), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
    });

    testWidgets('the entry is German on a German phone', (tester) async {
      await tester.pumpWidget(
        TichuApp(
          storage: MemoryStorage(),
          locale: const Locale('de'),
          bluetooth: parts,
        ),
      );
      await tester.pumpAndSettle();
      expect(find.text('Verbindungstest'), findsOneWidget);
    });
  });

  testWidgets('INV-7 the link test is German on a German phone', (
    tester,
  ) async {
    await pumpLinkTest(tester, locale: const Locale('de'));
    expect(find.text('Verbindungstest'), findsOneWidget);
    expect(find.text('Tisch eröffnen'), findsOneWidget);
    expect(find.text('Tisch beitreten'), findsOneWidget);
    expect(find.text('Protokoll kopieren'), findsOneWidget);
    peripheral.state = HostingState.bluetoothOff;
    await tap(tester, 'link-host');
    expect(textOf(tester, 'link-problem'), 'Bluetooth ist aus.');
    peripheral.state = HostingState.ready;
    await tap(tester, 'link-host');
    expect(
      textOf(tester, 'link-seat-0'),
      'Platz 0: Phone aaaa (dieses Telefon)',
    );
    expect(textOf(tester, 'link-seat-1'), 'Platz 1: frei');
    expect(find.text('Start: 250 Punkte'), findsOneWidget);
    expect(find.text('Verlassen'), findsOneWidget);
    await tap(tester, 'link-leave');
  });

  test('INV-7 every problem of the link test has a text of its own in '
      'both languages', () {
    final texts = <String>{};
    for (final locale in AppLocalizations.supportedLocales) {
      final l10n = lookupAppLocalizations(locale);
      for (final problem in LinkTestProblem.values) {
        texts.add(linkTestProblemText(l10n, problem));
      }
    }
    expect(texts, hasLength(LinkTestProblem.values.length * 2));
  });

  for (final size in [phoneSize, smallPhoneSize]) {
    for (final locale in AppLocalizations.supportedLocales) {
      testWidgets('layout: the link test fits a phone of '
          '${size.width.toInt()} x ${size.height.toInt()} in '
          '${locale.languageCode}, as a host in a match and as a joiner '
          'with a problem', (tester) async {
        await tester.runAsync(loadPhoneFont);
        await pumpLinkTest(tester, locale: locale, size: size);
        expect(tester.takeException(), isNull);
        await tap(tester, 'link-host');
        final other = OtherPhone(radio, 'phone-1', 'bbbb000000000001');
        await other.join(tester);
        expect(tester.takeException(), isNull);
        await tap(tester, 'link-start-5000');
        for (var i = 0; i < 10; i++) {
          await settle(tester, second);
        }
        expect(tester.takeException(), isNull);
        // Every button of the left side is inside the screen.
        final leave = tester.getRect(byKey('link-leave'));
        expect(leave.bottom, lessThanOrEqualTo(size.height));
        expect(leave.right, lessThan(tester.getRect(byKey('link-log')).left));
        await tap(tester, 'link-leave');
        // The longest problem text.
        central.permissionDenied = true;
        await tap(tester, 'link-join');
        expect(byKey('link-problem'), findsOneWidget);
        expect(tester.takeException(), isNull);
        final join = tester.getRect(byKey('link-join'));
        expect(join.bottom, lessThanOrEqualTo(size.height));
        await other.leave(tester);
      });
    }
  }
}
