import 'dart:async';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/ble/ble_host_link.dart';
import 'package:tichu_app/ble/ble_ports.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/look.dart';
import 'package:tichu_app/match/match_screen.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_app/table/rejoin.dart';
import 'package:tichu_app/table/table_controller.dart';
import 'package:tichu_app/table/tables_screen.dart';
import 'package:tichu_bots/tichu_bots.dart';
import 'package:tichu_engine/tichu_engine.dart';
import 'package:tichu_table/tichu_table.dart';

import '../ble/fake_ble.dart';
import '../support.dart';
import 'table_support.dart';

void main() {
  late FakeRadio radio;
  late FakePeripheralPort peripheral;
  late FakeCentralPort central;
  late List<bool> screenOn;
  late MemoryStorage storage;
  final others = <TablePhone>[];

  setUp(() {
    radio = FakeRadio();
    peripheral = radio.peripheral('this-phone');
    central = radio.central('this-phone');
    screenOn = [];
    storage = playerStorage('aaaa000000000000', 'Anna');
    others.clear();
  });

  /// Starts the app of the phone of the test, with [levels] as its bot
  /// levels.
  Future<void> pumpApp(
    WidgetTester tester, {
    Locale locale = const Locale('en'),
    Size size = phoneSize,
    List<BotLevel> levels = appBotLevels,
  }) async {
    tester.view.physicalSize = size;
    tester.view.devicePixelRatio = 1;
    addTearDown(tester.view.reset);
    // An app that ran before ends first: its search uses the same radio.
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    await tester.pumpWidget(
      TichuApp(
        key: UniqueKey(),
        storage: storage,
        locale: locale,
        botLevels: levels,
        bluetooth: BluetoothParts(
          peripheral: peripheral,
          central: central,
          keepScreenOn: (on) async => screenOn.add(on),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  /// Starts the app and taps "Play with friends".
  Future<void> pumpTables(
    WidgetTester tester, {
    Locale locale = const Locale('en'),
    Size size = phoneSize,
    List<BotLevel> levels = appBotLevels,
  }) async {
    await pumpApp(tester, locale: locale, size: size, levels: levels);
    await tester.tap(byKey('play-with-friends'));
    await tester.pumpAndSettle();
    await settle(tester);
  }

  Future<void> tap(WidgetTester tester, String key) async {
    await tester.tap(byKey(key));
    await tester.pumpAndSettle();
    await settle(tester);
  }

  /// Another phone with no screen and the stored name [name].
  TablePhone other(
    String deviceId,
    String name, {
    List<BotLevel> levels = appBotLevels,
  }) {
    final phone = TablePhone(
      radio,
      deviceId,
      name: name,
      playerId: 'bbbb00000000000${others.length}',
      levels: levels,
    );
    others.add(phone);
    return phone;
  }

  /// Another phone that hosts an open table.
  Future<TablePhone> hostOf(
    WidgetTester tester,
    String deviceId,
    String name, {
    List<BotLevel> levels = appBotLevels,
  }) async {
    final host = other(deviceId, name, levels: levels);
    await host.openOn(tester);
    await host.createOn(tester);
    expect(host.controller.stage, TableStage.openTable);
    return host;
  }

  /// Another phone that joins the table of the host phone [hostDeviceId].
  Future<TablePhone> joinerOf(
    WidgetTester tester,
    String hostDeviceId,
    String deviceId,
    String name,
  ) async {
    final joiner = other(deviceId, name);
    await joiner.openOn(tester);
    await joiner.joinOn(tester, hostDeviceId);
    expect(joiner.controller.stage, TableStage.openTable);
    return joiner;
  }

  /// Ends the app and the other phones: no timer of a table is left.
  Future<void> end(WidgetTester tester) async {
    await tester.pumpWidget(const SizedBox());
    await settle(tester);
    for (final phone in others) {
      await phone.closeOn(tester);
    }
    await settle(tester);
  }

  bool enabled(WidgetTester tester, String key) =>
      tester.widget<ButtonStyleButton>(byKey(key)).onPressed != null;

  /// True when the button [key] is drawn as the chosen one of its row:
  /// filled with the ink of the paper.
  bool chosen(WidgetTester tester, String key) =>
      tester
          .widget<Material>(
            find
                .descendant(of: byKey(key), matching: find.byType(Material))
                .first,
          )
          .color ==
      Look.ink;

  /// The middle of the seat plate of [seat].
  Offset seatAt(WidgetTester tester, int seat) =>
      tester.getCenter(byKey('table-seat-$seat'));

  /// The 2 lines of the seat plate of [seat].
  (String, String?) plate(WidgetTester tester, int seat) => (
    textOf(tester, 'table-seat-$seat-name'),
    byKey('table-seat-$seat-team').evaluate().isEmpty
        ? null
        : textOf(tester, 'table-seat-$seat-team'),
  );

  group('the entry on the home screen', () {
    testWidgets('an app with Bluetooth has the outlined button "Play with '
        'friends" under "New match", which opens the list of '
        'tables', (tester) async {
      await pumpApp(tester);
      expect(find.text('Play with friends'), findsOneWidget);
      expect(tester.widget(byKey('play-with-friends')), isA<OutlinedButton>());
      final newMatch = tester.getRect(byKey('new-match'));
      final friends = tester.getRect(byKey('play-with-friends'));
      expect(friends.top, greaterThanOrEqualTo(newMatch.bottom));
      expect(friends.left, newMatch.left);
      expect(friends.size, newMatch.size);
      expect(friends.height, 44);
      // The link test stays (story 3).
      expect(byKey('link-test'), findsOneWidget);
      expect(
        tester.getRect(byKey('link-test')).top,
        greaterThanOrEqualTo(friends.bottom),
      );

      await tap(tester, 'play-with-friends');
      expect(find.byType(TablesScreen), findsOneWidget);
      expect(textOf(tester, 'tables-title'), 'Play with friends');
      expect(find.text('Create a table'), findsOneWidget);
      expect(screenOn, isEmpty);

      await tap(tester, 'tables-back');
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(central.scanning, isNull);
      await end(tester);
    });

    testWidgets('an app with no Bluetooth has no entry', (tester) async {
      await tester.pumpWidget(
        TichuApp(storage: MemoryStorage(), locale: const Locale('en')),
      );
      await tester.pumpAndSettle();
      expect(byKey('play-with-friends'), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
    });

    testWidgets('the entry is German on a German phone', (tester) async {
      await pumpApp(tester, locale: const Locale('de'));
      expect(find.text('Mit Freunden spielen'), findsOneWidget);
      await end(tester);
    });

    testWidgets('the back button of the phone leaves the list like '
        '"Back"', (tester) async {
      await pumpTables(tester);
      expect(central.scanning, isNotNull);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      await settle(tester);
      expect(find.byType(TablesScreen), findsNothing);
      expect(central.scanning, isNull);
      await end(tester);
    });
  });

  group('E03-REQ-39 the name of the player', () {
    setUp(() => storage = playerStorage('aaaa000000000000'));

    testWidgets('with no stored name "Create a table" asks for the name in '
        'a sheet at the top; the button is off while the name is empty, '
        'and the confirmed name is stored and creates the '
        'table', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');

      expect(byKey('name-sheet'), findsOneWidget);
      expect(find.text('Your name'), findsOneWidget);
      expect(find.text('The others see it at the table'), findsOneWidget);
      // At the top of the screen: a keyboard covers the lower half.
      expect(tester.getRect(byKey('name-sheet')).bottom, lessThan(160));
      expect(enabled(tester, 'name-confirm'), isFalse);
      expect(peripheral.advertising, isNull);

      await tester.enterText(byKey('name-field'), '   ');
      await tester.pump();
      expect(enabled(tester, 'name-confirm'), isFalse);
      await tester.enterText(byKey('name-field'), ' Anna ');
      await tester.pump();
      expect(enabled(tester, 'name-confirm'), isTrue);

      await tap(tester, 'name-confirm');
      expect(byKey('name-sheet'), findsNothing);
      expect(storedPlayer(storage)?.name, 'Anna');
      expect(byKey('open-table'), findsOneWidget);
      expect(plate(tester, 0), ('Anna', 'you'));
      expect(peripheral.advertising!.name, 'Anna');
      await end(tester);
    });

    testWidgets('the field takes no 17th character', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tester.enterText(byKey('name-field'), 'abcdefghijklmnopqrst');
      await tester.pump();
      expect(
        tester.widget<TextField>(byKey('name-field')).controller!.text,
        'abcdefghijklmnop',
      );
      await tap(tester, 'name-confirm');
      expect(storedPlayer(storage)?.name, 'abcdefghijklmnop');
      expect(plate(tester, 0).$1, 'abcdefghijklmnop');
      await end(tester);
    });

    testWidgets('the key "done" of the keyboard confirms a name, and does '
        'nothing for an empty one', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      expect(byKey('name-sheet'), findsOneWidget);
      await tester.enterText(byKey('name-field'), 'Anna');
      await tester.testTextInput.receiveAction(TextInputAction.done);
      await tester.pumpAndSettle();
      await settle(tester);
      expect(byKey('name-sheet'), findsNothing);
      expect(byKey('open-table'), findsOneWidget);
      await end(tester);
    });

    testWidgets('closing the sheet does nothing: no name, no table', (
      tester,
    ) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tester.enterText(byKey('name-field'), 'Anna');
      // A tap beside the sheet closes it.
      await tester.tapAt(const Offset(400, 300));
      await tester.pumpAndSettle();
      await settle(tester);

      expect(byKey('name-sheet'), findsNothing);
      expect(byKey('tables-list'), findsOneWidget);
      expect(byKey('open-table'), findsNothing);
      expect(storedPlayer(storage)?.name, isNull);
      expect(peripheral.advertising, isNull);
      expect(screenOn, isEmpty);
      // The next tap asks again.
      await tap(tester, 'table-create');
      expect(byKey('name-sheet'), findsOneWidget);
      expect(
        tester.widget<TextField>(byKey('name-field')).controller!.text,
        isEmpty,
      );
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      expect(byKey('name-sheet'), findsNothing);
      expect(byKey('tables-list'), findsOneWidget);
      await end(tester);
    });

    testWidgets('with no stored name a tap on a table asks for the name '
        'and then joins the table', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(byKey('name-sheet'), findsOneWidget);
      expect(host.names, ['Berta', null, null, null]);

      await tester.enterText(byKey('name-field'), 'Anna');
      await tester.pump();
      await tap(tester, 'name-confirm');
      expect(storedPlayer(storage)?.name, 'Anna');
      expect(byKey('open-table'), findsOneWidget);
      expect(host.names, ['Berta', 'Anna', null, null]);
      await end(tester);
    });

    testWidgets('a stored name: no sheet, also after a restart of the '
        'app', (tester) async {
      storage = playerStorage('aaaa000000000000', 'Anna');
      await pumpTables(tester);
      await tap(tester, 'table-create');
      expect(byKey('name-sheet'), findsNothing);
      expect(plate(tester, 0), ('Anna', 'you'));
      await tap(tester, 'table-leave');
      expect(peripheral.advertising, isNull);

      // The app starts again.
      await pumpTables(tester);
      await tap(tester, 'table-create');
      expect(byKey('name-sheet'), findsNothing);
      expect(plate(tester, 0), ('Anna', 'you'));
      await end(tester);
    });

    testWidgets('a stored name that is too long counts as none', (
      tester,
    ) async {
      storage = playerStorage('aaaa000000000000', 'abcdefghijklmnopq');
      await pumpTables(tester);
      await tap(tester, 'table-create');
      expect(byKey('name-sheet'), findsOneWidget);
      await end(tester);
    });

    testWidgets('with a keyboard that covers the lower 200 pixels of an '
        '800 x 360 screen, the field and its button stay in '
        'view', (tester) async {
      await tester.runAsync(loadPhoneFont);
      for (final locale in ['en', 'de']) {
        await pumpTables(tester, locale: Locale(locale));
        await tap(tester, 'table-create');
        tester.view.viewInsets = const FakeViewPadding(bottom: 200);
        addTearDown(tester.view.resetViewInsets);
        await tester.pumpAndSettle();

        expect(tester.takeException(), isNull);
        const free = Rect.fromLTWH(0, 0, 800, 160);
        for (final key in ['name-sheet', 'name-field', 'name-confirm']) {
          final rect = tester.getRect(byKey(key));
          expect(free.expandToInclude(rect), free, reason: '$key $locale');
          expect(byKey(key).hitTestable(), findsOneWidget);
        }
        expect(tester.getSize(byKey('name-confirm')).height, 44);
        tester.view.resetViewInsets();
        await end(tester);
      }
    });
  });

  group('E03-REQ-42 the list of tables', () {
    testWidgets('with no table nearby the list says that the search goes '
        'on', (tester) async {
      await pumpTables(tester);
      expect(find.text('Tables nearby'), findsOneWidget);
      expect(
        textOf(tester, 'tables-none'),
        'No table found yet. The search goes on.',
      );
      expect(byKey('tables-problem'), findsNothing);
      expect(byKey('table-try-again'), findsNothing);
      expect(tester.widget(byKey('table-create')), isA<FilledButton>());
      expect(tester.widget(byKey('tables-back')), isA<OutlinedButton>());
      // One ochre button.
      expect(find.byType(FilledButton), findsOneWidget);
      await end(tester);
    });

    testWidgets('2 hosts advertise: the list shows both tables by the names '
        'of their hosts, also one that comes later', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      expect(find.text('Berta’s table'), findsOneWidget);
      expect(byKey('tables-none'), findsNothing);

      await hostOf(tester, 'host-2', 'Carl');
      await settle(tester);
      expect(find.text('Berta’s table'), findsOneWidget);
      expect(find.text('Carl’s table'), findsOneWidget);
      expect(
        tester.getRect(byKey('table-host-2')).top,
        greaterThanOrEqualTo(tester.getRect(byKey('table-host-1')).bottom),
      );
      expect(tester.getSize(byKey('table-host-1')).height, greaterThan(43));
      await end(tester);
    });

    testWidgets('a table with no name in its advertisement has a text in '
        'place of the name', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      host.peripheral.advertising = (serviceId: tableServiceId, name: '');
      await pumpTables(tester);
      expect(find.text('Table with no name'), findsOneWidget);
      await end(tester);
    });

    testWidgets('a tap on a table: "Connecting" with a way back while the '
        'host does not answer, and the list again after "Back"', (
      tester,
    ) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      host.peripheral.reachable = false;

      await tap(tester, 'table-host-1');
      expect(textOf(tester, 'table-wait'), 'Connecting …');
      expect(textOf(tester, 'table-wait-name'), 'Berta’s table');
      expect(byKey('tables-list'), findsNothing);
      expect(screenOn, [true]);
      // The link tries until the player goes back.
      await settle(tester, const Duration(seconds: 30));
      expect(textOf(tester, 'table-wait'), 'Connecting …');

      await tap(tester, 'table-back');
      expect(byKey('tables-list'), findsOneWidget);
      expect(byKey('tables-problem'), findsNothing);
      expect(screenOn, [true, false]);
      await end(tester);
    });

    testWidgets('the back button of the phone is the way back from '
        '"Connecting"', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      host.peripheral.reachable = false;
      await tap(tester, 'table-host-1');
      expect(byKey('table-wait'), findsOneWidget);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      await settle(tester);
      expect(find.byType(TablesScreen), findsOneWidget);
      expect(byKey('tables-list'), findsOneWidget);
      await end(tester);
    });

    testWidgets('a tap on a table shows its seating with the own seat at '
        'the bottom', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');

      expect(byKey('open-table'), findsOneWidget);
      expect(host.names, ['Berta', 'Anna', null, null]);
      expect(plate(tester, 1), ('Anna', 'you'));
      // Seat 0 is the seat before the own one: on the left.
      expect(plate(tester, 0), ('Berta', 'opponent'));
      expect(plate(tester, 2), ('Bot: Rules', 'opponent'));
      expect(plate(tester, 3), ('Bot: Rules', 'your partner'));
      final own = seatAt(tester, 1);
      expect(own.dy, greaterThan(seatAt(tester, 0).dy));
      expect(own.dy, greaterThan(seatAt(tester, 2).dy));
      expect(seatAt(tester, 3).dy, lessThan(seatAt(tester, 0).dy));
      expect(seatAt(tester, 0).dx, lessThan(own.dx));
      expect(seatAt(tester, 2).dx, greaterThan(own.dx));
      expect((seatAt(tester, 3).dx - own.dx).abs(), lessThan(1));
      expect(screenOn, [true]);
      await end(tester);
    });
  });

  group('E03-REQ-43 the seating of the open table', () {
    testWidgets('a host, 2 joiners and one empty seat, on the phone of the '
        'host: own seat bottom, partner top, opponents left and right as '
        'in the match, each with "you", "your partner" or '
        '"opponent"', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      final carl = await joinerOf(tester, 'this-phone', 'phone-c', 'Carl');
      await settle(tester);

      expect(plate(tester, 0), ('Anna', 'you'));
      expect(plate(tester, 1), ('Berta', 'opponent'));
      expect(plate(tester, 2), ('Carl', 'your partner'));
      expect(plate(tester, 3), ('Bot: Rules', 'opponent'));
      final own = seatAt(tester, 0);
      // The next seat in play order is on the right, as in the match.
      expect(seatAt(tester, 1).dx, greaterThan(own.dx));
      expect(seatAt(tester, 3).dx, lessThan(own.dx));
      expect(seatAt(tester, 2).dy, lessThan(seatAt(tester, 1).dy));
      expect(seatAt(tester, 1).dy, lessThan(own.dy));
      expect((seatAt(tester, 1).dy - seatAt(tester, 3).dy).abs(), lessThan(1));
      // A tap target is 44 high or more.
      for (var seat = 0; seat < seatCount; seat++) {
        expect(
          tester.getSize(byKey('table-seat-$seat')).height,
          greaterThanOrEqualTo(44),
        );
      }
      expect(berta.names, ['Anna', 'Berta', 'Carl', null]);
      expect(carl.controller.seat, 2);
      await end(tester);
    });

    testWidgets('the same table on the phone of a joiner: its own seat is '
        'at the bottom', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await joinerOf(tester, 'host-1', 'phone-c', 'Carl');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(host.names, ['Berta', 'Carl', 'Anna', null]);

      expect(plate(tester, 2), ('Anna', 'you'));
      expect(plate(tester, 0), ('Berta', 'your partner'));
      expect(plate(tester, 1), ('Carl', 'opponent'));
      expect(plate(tester, 3), ('Bot: Rules', 'opponent'));
      final own = seatAt(tester, 2);
      expect(seatAt(tester, 0).dy, lessThan(seatAt(tester, 1).dy));
      expect(seatAt(tester, 3).dx, greaterThan(own.dx));
      expect(seatAt(tester, 1).dx, lessThan(own.dx));
      expect(own.dy, greaterThan(seatAt(tester, 1).dy));
      // A joiner reads that the host starts, and has no button for it.
      expect(textOf(tester, 'table-host-starts'), 'The host starts the match.');
      expect(byKey('table-start'), findsNothing);
      expect(byKey('table-hint'), findsNothing);
      expect(byKey('table-not-linked'), findsNothing);
      expect(find.byType(FilledButton), findsNothing);
      await end(tester);
    });

    testWidgets('E03-REQ-06: the host player taps a seat and picks another '
        'seat: both holders swap on every phone', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      await settle(tester);
      expect(textOf(tester, 'table-hint'), 'Tap a seat to change it.');

      // The seat of a player: a swap with each other seat, and no level.
      await tap(tester, 'table-seat-1');
      expect(byKey('seat-sheet'), findsOneWidget);
      expect(textOf(tester, 'seat-sheet-title'), 'Berta');
      expect(find.text('Swap with'), findsOneWidget);
      expect(find.text('Bot level'), findsNothing);
      expect(byKey('seat-swap-1'), findsNothing);
      expect(
        find.descendant(of: byKey('seat-swap-0'), matching: find.text('Anna')),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('seat-swap-3'),
          matching: find.text('Bot: Rules'),
        ),
        findsOneWidget,
      );
      for (final seat in [0, 2, 3]) {
        expect(tester.getSize(byKey('seat-swap-$seat')).height, 44);
      }

      await tap(tester, 'seat-swap-3');
      expect(byKey('seat-sheet'), findsNothing);
      expect(plate(tester, 3), ('Berta', 'opponent'));
      expect(plate(tester, 1), ('Bot: Rules', 'opponent'));
      expect(berta.names, ['Anna', null, null, 'Berta']);
      expect(berta.controller.seat, 3);

      // The host player moves like every player, and stays at the bottom.
      await tap(tester, 'table-seat-0');
      expect(textOf(tester, 'seat-sheet-title'), 'Anna');
      await tap(tester, 'seat-swap-2');
      expect(plate(tester, 2), ('Anna', 'you'));
      expect(plate(tester, 0), ('Bot: Rules', 'your partner'));
      expect(plate(tester, 3), ('Berta', 'opponent'));
      expect(seatAt(tester, 2).dy, greaterThan(seatAt(tester, 3).dy));
      // Seat 3 is the next seat after seat 2: on the right.
      expect(seatAt(tester, 3).dx, greaterThan(seatAt(tester, 2).dx));
      expect(berta.names, [null, null, 'Anna', 'Berta']);
      await end(tester);
    });

    testWidgets('an empty seat swaps with a player, not with another empty '
        'seat', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tap(tester, 'table-seat-2');
      expect(byKey('seat-swap-0'), findsOneWidget);
      expect(byKey('seat-swap-1'), findsNothing);
      expect(byKey('seat-swap-3'), findsNothing);
      await tap(tester, 'seat-swap-0');
      expect(plate(tester, 2), ('Anna', 'you'));
      expect(plate(tester, 0), ('Bot: Rules', 'your partner'));
      await end(tester);
    });

    testWidgets('the host moves a joiner: the joiner sees its new seat at '
        'the bottom', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(plate(tester, 1), ('Anna', 'you'));

      host.controller.swapSeats(1, 2);
      await settle(tester);

      expect(plate(tester, 2), ('Anna', 'you'));
      expect(plate(tester, 0), ('Berta', 'your partner'));
      expect(plate(tester, 1), ('Bot: Rules', 'opponent'));
      final own = seatAt(tester, 2);
      expect(own.dy, greaterThan(seatAt(tester, 1).dy));
      expect(seatAt(tester, 0).dy, lessThan(seatAt(tester, 1).dy));
      expect((seatAt(tester, 0).dx - own.dx).abs(), lessThan(1));
      await end(tester);
    });

    testWidgets('only the host changes the table: a joiner has no sheet '
        'for the seat of a player, and no choice in the sheet of a '
        'bot', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');

      await tester.tap(byKey('table-seat-0'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);
      await tester.tap(byKey('table-seat-1'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);

      await tap(tester, 'table-seat-2');
      expect(byKey('seat-sheet'), findsOneWidget);
      expect(find.text('Swap with'), findsNothing);
      expect(find.text('Bot level'), findsNothing);
      expect(
        find.descendant(
          of: byKey('seat-sheet'),
          matching: find.byType(OutlinedButton),
        ),
        findsNothing,
      );
      await tap(tester, 'seat-sheet-close');
      expect(byKey('seat-sheet'), findsNothing);
      await end(tester);
    });

    testWidgets('a joiner whose link is down sees one line that the phone '
        'tries again', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(byKey('table-not-linked'), findsNothing);

      host.peripheral.reachable = false;
      radio.breakConnection(central);
      await settle(tester);
      expect(
        textOf(tester, 'table-not-linked'),
        'No link to the host. The phone tries again.',
      );
      expect(byKey('open-table'), findsOneWidget);

      host.peripheral.reachable = true;
      await settle(tester, const Duration(seconds: 1));
      expect(byKey('table-not-linked'), findsNothing);
      expect(plate(tester, 1), ('Anna', 'you'));
      await end(tester);
    });
  });

  group('E03-REQ-40 the target points', () {
    testWidgets('the host player picks 500 in the menu of the open table: '
        'host and joiner show 500', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      await settle(tester);
      expect(textOf(tester, 'table-target-text'), 'Target points: 1000');
      expect(tester.getSize(byKey('table-target')).height, 44);
      expect(berta.controller.targetPoints, 1000);

      await tap(tester, 'table-target');
      for (final points in [250, 500, 1000, 1500, 2000]) {
        expect(byKey('table-target-$points'), findsOneWidget);
      }
      await tap(tester, 'table-target-500');

      expect(byKey('table-target-250'), findsNothing);
      expect(textOf(tester, 'table-target-text'), 'Target points: 500');
      expect(berta.controller.targetPoints, 500);
      await end(tester);
    });

    testWidgets('a joiner reads the target points of the host and has no '
        'menu', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(textOf(tester, 'table-target-text'), 'Target points: 1000');

      host.controller.setTargetPoints(250);
      await settle(tester);
      expect(textOf(tester, 'table-target-text'), 'Target points: 250');

      expect(byKey('table-target'), findsNothing);
      await tester.tap(byKey('table-target-text'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(byKey('table-target-500'), findsNothing);
      await end(tester);
    });
  });

  group('E03-REQ-41, E03-REQ-46 the bot of an empty seat', () {
    testWidgets('the host player taps an empty seat: the sheet names the '
        'level, how it plays and what the bot may know, and lists the 4 '
        'levels', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tap(tester, 'table-seat-2');

      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Rules');
      expect(
        textOf(tester, 'seat-sheet-plays'),
        'Plays by fixed rules of thumb',
      );
      expect(
        textOf(tester, 'seat-sheet-information'),
        'It sees only what a player in this seat sees.',
      );
      expect(byKey('seat-sheet-limits'), findsNothing);
      expect(find.text('Bot level'), findsOneWidget);
      for (final (level, name) in [
        (0, 'Random'),
        (1, 'Rules'),
        (2, 'Search'),
        (3, 'Search, strong'),
      ]) {
        expect(
          find.descendant(
            of: byKey('seat-level-$level'),
            matching: find.text(name),
          ),
          findsOneWidget,
        );
        expect(tester.getSize(byKey('seat-level-$level')).height, 44);
        // The level of the seat is marked as chosen, not as "off": dark
        // with light text. The others are outlined on the paper.
        expect(enabled(tester, 'seat-level-$level'), isTrue);
        expect(chosen(tester, 'seat-level-$level'), level == 1);
      }
      // A sheet that asks has no ochre button of its own.
      expect(
        find.descendant(
          of: byKey('seat-sheet'),
          matching: find.byType(FilledButton),
        ),
        findsNothing,
      );
      await tester.tapAt(const Offset(790, 350));
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);
      await end(tester);
    });

    testWidgets('the host player picks another level: every phone shows '
        'it at the seat, with the limits of the level', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      await settle(tester);

      await tap(tester, 'table-seat-2');
      await tap(tester, 'seat-level-2');
      expect(byKey('seat-sheet'), findsNothing);
      expect(plate(tester, 2), ('Bot: Search', 'your partner'));
      expect(plate(tester, 3), ('Bot: Rules', 'opponent'));
      final level = berta.controller.levelOf(2)!;
      expect(level.level, SearchBot.level);
      expect(level.deals, 40);
      expect(level.budget, const Duration(seconds: 1));

      // The sheet of the seat names the new level and its limits.
      await tap(tester, 'table-seat-2');
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Search');
      expect(
        textOf(tester, 'seat-sheet-plays'),
        'Tries out how the cards could lie',
      );
      expect(
        textOf(tester, 'seat-sheet-limits'),
        'At most 40 deals and 1 s per move.',
      );
      expect(chosen(tester, 'seat-level-2'), isTrue);
      expect(chosen(tester, 'seat-level-1'), isFalse);
      await end(tester);
    });

    testWidgets('the levels of the sheet are those of the app, with the '
        'limits of the level screen', (tester) async {
      await pumpTables(
        tester,
        levels: [
          randomBotLevel,
          searchStrongBotLevel.withLimits(
            deals: 800,
            budget: const Duration(milliseconds: 500),
          ),
        ],
      );
      await tap(tester, 'table-create');
      // No level "Rules": the first level of the app.
      expect(plate(tester, 1).$1, 'Bot: Random');
      await tap(tester, 'table-seat-1');
      expect(byKey('seat-level-0'), findsOneWidget);
      expect(byKey('seat-level-3'), findsOneWidget);
      expect(byKey('seat-level-1'), findsNothing);
      expect(byKey('seat-level-2'), findsNothing);
      await tap(tester, 'seat-level-3');
      await tap(tester, 'table-seat-1');
      expect(
        textOf(tester, 'seat-sheet-limits'),
        'At most 800 deals and 0.5 s per move.',
      );
      await end(tester);
    });

    testWidgets('INV-2: a joiner taps a bot seat: the sheet names the '
        'level, how it plays, what the bot may know and the limits of the '
        'bot specification of the host', (tester) async {
      final host = await hostOf(
        tester,
        'host-1',
        'Berta',
        levels: [
          randomBotLevel,
          rulesBotLevel,
          searchBotLevel.withLimits(
            deals: 400,
            budget: const Duration(seconds: 2),
          ),
          searchStrongBotLevel,
        ],
      );
      host.controller.setLevel(3, host.controller.levels[2]);
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(plate(tester, 3), ('Bot: Search', 'your partner'));

      await tap(tester, 'table-seat-3');
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Search');
      expect(
        textOf(tester, 'seat-sheet-plays'),
        'Tries out how the cards could lie',
      );
      expect(
        textOf(tester, 'seat-sheet-information'),
        'It sees only what a player in this seat sees.',
      );
      // Not the limits of this phone (40 deals, 1 s).
      expect(
        textOf(tester, 'seat-sheet-limits'),
        'At most 400 deals and 2 s per move.',
      );
      await tap(tester, 'seat-sheet-close');

      await tap(tester, 'table-seat-2');
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Rules');
      expect(byKey('seat-sheet-limits'), findsNothing);
      await end(tester);
    });

    testWidgets('a table that names no bot for an empty seat, as the link '
        'test: the seat reads "Free" and has no sheet', (tester) async {
      final port = radio.peripheral('host-7');
      final link = BleHostLink(port);
      await tester.runAsync(() => link.start('Tester'));
      final table = TableHost(link: link, playerId: 'p-host', playerName: 'T');
      await pumpTables(tester);
      await tap(tester, 'table-host-7');

      expect(plate(tester, 1), ('Anna', 'you'));
      expect(plate(tester, 2), ('Free', 'opponent'));
      expect(plate(tester, 3), ('Free', 'your partner'));
      expect(byKey('table-target-text'), findsNothing);
      await tester.tap(byKey('table-seat-2'), warnIfMissed: false);
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);
      await end(tester);
      await tester.runAsync(table.close);
    });
  });

  group('E03-REQ-44 the start of the match', () {
    testWidgets('"Start match" is off at a table with no joiner', (
      tester,
    ) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      expect(find.text('Start match'), findsOneWidget);
      expect(tester.widget(byKey('table-start')), isA<FilledButton>());
      expect(tester.getSize(byKey('table-start')).height, 44);
      expect(enabled(tester, 'table-start'), isFalse);
      expect(tester.widget(byKey('table-leave')), isA<OutlinedButton>());
      expect(find.byType(FilledButton), findsOneWidget);
      await end(tester);
    });

    testWidgets('the host player taps "Start match" with 1 joiner: both '
        'phones show the match of their seat with their own hand, and the '
        '2 empty seats play with their bots', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      await settle(tester);
      expect(enabled(tester, 'table-start'), isTrue);
      await tap(tester, 'table-seat-3');
      await tap(tester, 'seat-level-0');

      await tap(tester, 'table-start');

      expect(find.byType(MatchScreen), findsOneWidget);
      expect(byKey('open-table'), findsNothing);
      final session = tester.widget<MatchScreen>(find.byType(MatchScreen));
      expect(session.session.seat, 0);
      expect(session.onPlayAgain, isNull);
      expect(handCards(tester), hasLength(8));
      expect(byKey('grand-tichu-no'), findsOneWidget);
      // The seats of the match have the names of the table.
      expect(labelOf(tester, 'seat-1-name'), 'Berta');
      final holders = session.session.view.holders;
      expect(holders[2], isA<BotHolder>());
      expect((holders[2] as BotHolder).spec.level, HeuristicBot.level);
      expect((holders[3] as BotHolder).spec.level, RandomBot.level);
      expect(session.session.view.view.targetPoints, 1000);

      final theirs = berta.controller.session!;
      expect(berta.controller.stage, TableStage.match);
      expect(theirs.seat, 1);
      expect(theirs.view.view.hand, hasLength(8));
      expect([
        for (final card in theirs.view.view.hand) '$card',
      ], isNot(handCards(tester)));
      expect(theirs.view.holders, holders);
      expect(screenOn, [true]);
      await end(tester);
    });

    testWidgets('the host starts the match: the phone of a joiner opens '
        'the match screen for its seat, and an open sheet goes '
        'away', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      await tap(tester, 'table-seat-2');
      expect(byKey('seat-sheet'), findsOneWidget);

      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();

      // Also not under the match screen, where a finder skips it.
      expect(
        find.byKey(const Key('seat-sheet'), skipOffstage: false),
        findsNothing,
      );
      expect(find.byType(MatchScreen), findsOneWidget);
      final screen = tester.widget<MatchScreen>(find.byType(MatchScreen));
      expect(screen.session, isA<RemoteGameSession>());
      expect(screen.session.seat, 1);
      expect(screen.onPlayAgain, isNull);
      expect(handCards(tester), hasLength(8));
      expect(handCards(tester), [
        for (final card in [
          ...screen.session.view.view.hand,
        ]..sort((a, b) => a.strength - b.strength))
          '$card',
      ]);
      // The host player sits before seat 1: on the left.
      expect(labelOf(tester, 'seat-0-name'), 'Berta');

      // No sheet is left under the match: the way back leads home.
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      await tap(tester, 'leave-yes');
      expect(byKey('seat-sheet'), findsNothing);
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      await end(tester);
    });
  });

  group('E03-REQ-45 the end of a match at a table', () {
    testWidgets('the host player leaves through the menu: the table is '
        'closed for the joiner, and the host is on the home '
        'screen', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      await settle(tester);
      await tap(tester, 'table-start');
      final theirs = berta.controller.session!;

      await tester.tap(byKey('menu-button'));
      await tester.pumpAndSettle();
      await tester.tap(byKey('leave'));
      await tester.pumpAndSettle();
      // E03-REQ-53: "Stay" and a tap beside the sheet change nothing.
      for (final stay in [
        () => tester.tap(byKey('leave-stay')),
        () => tester.tapAt(const Offset(5, 5)),
      ]) {
        expect(find.text('End the table for all players?'), findsOneWidget);
        await stay();
        await tester.pumpAndSettle();
        await settle(tester);
        expect(byKey('leave-question'), findsNothing);
        expect(find.byType(MatchScreen), findsOneWidget);
        expect(theirs.failure, isNull);
        await tester.binding.handlePopRoute();
        await tester.pumpAndSettle();
      }
      await tap(tester, 'leave-yes');

      expect(find.byType(MatchScreen), findsNothing);
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(peripheral.advertising, isNull);
      expect(screenOn, [true, false]);
      expect(
        theirs.failure,
        isA<TableClosed>().having(
          (closed) => closed.reason,
          'reason',
          TableClosedReason.endedByHost,
        ),
      );
      await end(tester);
    });

    testWidgets('the host leaves during the match: the joiner reads that '
        'the host has closed the table, with a button home and no raw '
        'error text', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(byKey('failure'), findsNothing);

      await host.closeOn(tester);

      expect(find.byType(MatchScreen), findsOneWidget);
      expect(textOf(tester, 'failure'), 'The host has closed the table.');
      expect(find.textContaining('TableClosed'), findsNothing);
      expect(find.textContaining('error'), findsNothing);
      expect(screenOn, [true]);

      await tester.tap(byKey('failure-home'));
      await tester.pumpAndSettle();
      await settle(tester);
      expect(find.byType(MatchScreen), findsNothing);
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      expect(screenOn, [true, false]);
      expect(central.scanning, isNull);
      await end(tester);
    });

    testWidgets('the back button of the phone leaves the match of a table '
        'to the home screen', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(find.byType(MatchScreen), findsOneWidget);

      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      // E03-REQ-53: the phone of a joiner asks too.
      expect(find.text('Leave the table?'), findsOneWidget);
      expect(host.controller.drops, 0);
      await tap(tester, 'leave-yes');
      expect(find.byType(MatchScreen), findsNothing);
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('new-match'), findsOneWidget);
      // The player has just left: no offer in the same start of the app.
      expect(byKey('rejoin-offer'), findsNothing);
      expect(screenOn, [true, false]);
      // The seat waits for its player at the host (story 5 shows it).
      expect(
        host.controller.session!.view.holders[1],
        const HumanHolder('Anna', waiting: true),
      );
      await end(tester);
    });
  });

  group('E03-REQ-47 the host refuses the join', () {
    testWidgets('the table is full: back on the list with the reason', (
      tester,
    ) async {
      await hostOf(tester, 'host-1', 'Berta');
      await joinerOf(tester, 'host-1', 'phone-c', 'Carl');
      await joinerOf(tester, 'host-1', 'phone-d', 'Dora');
      await joinerOf(tester, 'host-1', 'phone-e', 'Emil');
      await pumpTables(tester);

      await tap(tester, 'table-host-1');

      expect(byKey('tables-list'), findsOneWidget);
      expect(textOf(tester, 'tables-problem'), 'This table is full.');
      expect(find.text('Berta’s table'), findsOneWidget);
      expect(byKey('open-table'), findsNothing);
      expect(screenOn, [true, false]);
      // The search runs: nothing to try again.
      expect(byKey('table-try-again'), findsNothing);
      await end(tester);
    });

    testWidgets('the host runs another version of the app: back on the '
        'list with that reason', (tester) async {
      final old = RefusingHost(radio, 'host-9', RefuseReason.versionMismatch);
      await tester.runAsync(() => old.start('Old app'));
      await pumpTables(tester);

      await tap(tester, 'table-host-9');

      expect(byKey('tables-list'), findsOneWidget);
      expect(
        textOf(tester, 'tables-problem'),
        'The 2 phones run different versions of the app. Update the app on '
        'both.',
      );
      await settle(tester, const Duration(seconds: 10));
      expect(old.hellos, 1);
      // The next tap takes the text away.
      await tap(tester, 'table-create');
      await tap(tester, 'table-leave');
      expect(byKey('tables-problem'), findsNothing);
      await end(tester);
      await tester.runAsync(old.link.close);
    });
  });

  group('E03-REQ-48 Bluetooth is not ready', () {
    testWidgets('Bluetooth is off at the start: the text says to switch it '
        'on, and "Try again" starts the search', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      peripheral.state = HostingState.bluetoothOff;
      await pumpTables(tester);

      expect(
        textOf(tester, 'tables-problem'),
        'Bluetooth is off. Switch it on to play with friends.',
      );
      expect(byKey('tables-none'), findsNothing);
      expect(find.text('Try again'), findsOneWidget);
      expect(tester.widget(byKey('table-try-again')), isA<OutlinedButton>());
      expect(tester.getSize(byKey('table-try-again')).height, 44);
      expect(tester.takeException(), isNull);

      peripheral.state = HostingState.ready;
      await tap(tester, 'table-try-again');
      expect(byKey('tables-problem'), findsNothing);
      expect(byKey('table-try-again'), findsNothing);
      expect(find.text('Berta’s table'), findsOneWidget);
      await end(tester);
    });

    testWidgets('Bluetooth goes off while the list shows, and comes back: '
        'the text, and then the list again with no tap', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      expect(find.text('Berta’s table'), findsOneWidget);

      central.switchBluetooth(on: false);
      await settle(tester);
      expect(
        textOf(tester, 'tables-problem'),
        'Bluetooth is off. Switch it on to play with friends.',
      );
      expect(find.text('Berta’s table'), findsNothing);
      expect(byKey('table-try-again'), findsOneWidget);

      central.switchBluetooth(on: true);
      await settle(tester);
      expect(byKey('tables-problem'), findsNothing);
      expect(find.text('Berta’s table'), findsOneWidget);
      await end(tester);
    });

    testWidgets('the app has no Bluetooth permission: the text says where '
        'to allow it', (tester) async {
      central.permissionDenied = true;
      await pumpTables(tester);
      expect(
        textOf(tester, 'tables-problem'),
        'The app may not use Bluetooth. Allow Bluetooth for Tichu in the '
        'settings of the phone.',
      );
      expect(byKey('table-try-again'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await end(tester);
    });

    testWidgets('a phone that cannot advertise taps "Create a table": the '
        'text says that this phone can join tables only', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      peripheral.state = HostingState.noPeripheralMode;
      await pumpTables(tester);
      expect(byKey('tables-problem'), findsNothing);

      await tap(tester, 'table-create');

      expect(
        textOf(tester, 'tables-problem'),
        'This phone cannot create a table. It can join tables only.',
      );
      expect(byKey('open-table'), findsNothing);
      expect(find.text('Berta’s table'), findsOneWidget);
      expect(tester.takeException(), isNull);
      await end(tester);
    });

    testWidgets('a phone that does not know the state of its radio yet '
        'shows "Opening the table" with a way back', (tester) async {
      await pumpTables(tester);
      peripheral.state = HostingState.unknown;
      await tap(tester, 'table-create');

      expect(textOf(tester, 'table-wait'), 'Opening the table …');
      expect(byKey('table-wait-name'), findsNothing);
      expect(byKey('tables-list'), findsNothing);
      expect(tester.widget(byKey('table-back')), isA<OutlinedButton>());
      expect(find.byType(FilledButton), findsNothing);

      peripheral.state = HostingState.ready;
      await tap(tester, 'table-back');
      expect(byKey('tables-list'), findsOneWidget);
      expect(byKey('tables-problem'), findsNothing);
      expect(peripheral.advertising, isNull);
      expect(screenOn, [true, false]);
      await end(tester);
    });

    testWidgets('a radio failure: a text on the list', (tester) async {
      central.failScan = true;
      await pumpTables(tester);
      expect(
        textOf(tester, 'tables-problem'),
        'Bluetooth did not work. Check that it is on, and try again.',
      );
      expect(tester.takeException(), isNull);
      await end(tester);
    });
  });

  group('E03-REQ-42 the table is gone before the start', () {
    testWidgets('the host leaves the open table: the joiner is back on the '
        'list with a text', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      expect(byKey('open-table'), findsOneWidget);

      await host.leaveOn(tester);
      await settle(tester);

      expect(byKey('open-table'), findsNothing);
      expect(byKey('tables-list'), findsOneWidget);
      expect(
        textOf(tester, 'tables-problem'),
        'The host has closed the table.',
      );
      expect(screenOn, [true, false]);
      await end(tester);
    });

    testWidgets('the link is lost for 60 s: back on the list with its own '
        'text', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.peripheral.reachable = false;
      radio.breakConnection(central);
      await settle(tester);
      for (var i = 0; i < 61; i++) {
        await settle(tester, second);
      }
      expect(byKey('tables-list'), findsOneWidget);
      expect(
        textOf(tester, 'tables-problem'),
        'The link to the table was lost.',
      );
      await end(tester);
    });

    testWidgets('a seat sheet that is open when the table goes closes with '
        'it', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      await tap(tester, 'table-seat-2');
      expect(byKey('seat-sheet'), findsOneWidget);

      await host.leaveOn(tester);
      await settle(tester);
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);
      expect(byKey('tables-list'), findsOneWidget);
      await end(tester);
    });
  });

  group('E03-REQ-34 the screen stays on at a table', () {
    testWidgets('from "Create a table" until "Leave"; the back button of '
        'the phone leaves the open table to the list', (tester) async {
      await pumpTables(tester);
      expect(screenOn, isEmpty);
      await tap(tester, 'table-create');
      expect(screenOn, [true]);
      expect(find.text('Leave'), findsOneWidget);

      await tap(tester, 'table-leave');
      expect(byKey('tables-list'), findsOneWidget);
      expect(byKey('tables-problem'), findsNothing);
      expect(screenOn, [true, false]);
      expect(peripheral.advertising, isNull);

      await tap(tester, 'table-create');
      expect(screenOn, [true, false, true]);
      await tester.binding.handlePopRoute();
      await tester.pumpAndSettle();
      await settle(tester);
      expect(find.byType(TablesScreen), findsOneWidget);
      expect(byKey('tables-list'), findsOneWidget);
      expect(screenOn, [true, false, true, false]);
      await end(tester);
    });

    testWidgets('a screen that goes away with a table closes the '
        'table', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      expect(peripheral.advertising, isNotNull);
      await end(tester);
      expect(peripheral.advertising, isNull);
      expect(screenOn, [true, false]);
    });
  });

  group('a table whose match runs', () {
    testWidgets('a player who joins it reads one line that the host can '
        'give a seat between rounds, and "Leave"', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await joinerOf(tester, 'host-1', 'phone-c', 'Carl');
      host.controller.startMatch();
      await settle(tester);
      await pumpTables(tester);

      await tap(tester, 'table-host-1');

      expect(
        textOf(tester, 'table-waiting'),
        'The match is running. The host can give you a seat between rounds.',
      );
      expect(byKey('table-seat-0'), findsNothing);
      expect(byKey('table-start'), findsNothing);
      expect(find.byType(MatchScreen), findsNothing);
      await tap(tester, 'table-leave');
      expect(byKey('tables-list'), findsOneWidget);
      await end(tester);
    });
  });

  group('E03-REQ-57 no bot is left at a table whose match runs', () {
    for (final (locale, text) in [
      ('en', 'No seat is free at this table.'),
      ('de', 'An diesem Tisch ist kein Platz frei.'),
    ]) {
      testWidgets('the phone that waits says so ($locale)', (tester) async {
        // The host of 4 players tells the phone that it has no seat.
        final link = BleHostLink(radio.peripheral('host-7'));
        var seating = Seating.empty;
        for (var seat = 0; seat < seatCount; seat++) {
          seating = seating.withSeat(
            seat,
            TablePlayer(id: 'p-$seat', name: 'P$seat'),
          );
        }
        link.events.listen((event) {
          if (event case MessageReceived(:final peerId)) {
            unawaited(
              link.send(
                peerId,
                SeatingMessage(seating, yourSeat: null).toBytes(),
              ),
            );
          }
        });
        await tester.runAsync(() => link.start('Tina'));
        await pumpTables(tester, locale: Locale(locale));
        await tap(tester, 'table-host-7');
        expect(textOf(tester, 'table-waiting'), text);
        await end(tester);
        await tester.runAsync(link.close);
      });
    }
  });

  group('story 5: a player drops and comes back', () {
    /// This phone hosts; Berta (seat 1) and Carl (seat 2) have joined, a
    /// bot has seat 3, and the match runs.
    Future<(TablePhone, TablePhone)> pumpHost(WidgetTester tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      final berta = await joinerOf(tester, 'this-phone', 'phone-b', 'Berta');
      final carl = await joinerOf(tester, 'this-phone', 'phone-c', 'Carl');
      await tap(tester, 'table-start');
      return (berta, carl);
    }

    testWidgets('E03-REQ-49, E03-REQ-56, E03-REQ-50, E03-REQ-22: on the '
        'phone of the host the seat waits, the player picks a level, the '
        'bot plays "for Berta", and Berta gets the seat '
        'back', (tester) async {
      final (berta, carl) = await pumpHost(tester);
      final screen = tester.widget<MatchScreen>(find.byType(MatchScreen));
      final session = screen.session;
      final table = screen.table!;
      expect(byKey('seat-1-waits'), findsNothing);
      expect((table.drops, table.rejoins), (0, 0));

      peripheral.reachable = false;
      radio.breakConnection(berta.central);
      await settle(tester);
      expect(labelOf(tester, 'seat-1-name'), 'Berta');
      expect(textOf(tester, 'seat-1-waits'), 'waits');
      // E03-REQ-54: the match screen has the counts of the table.
      expect((table.drops, table.rejoins), (1, 0));
      expect(carl.controller.session!.view.holders, session.view.holders);

      await tap(tester, 'seat-1');
      await tap(tester, 'stand-in-1');
      expect(byKey('seat-1-information'), findsNothing);
      expect(labelOf(tester, 'seat-1-name'), 'Bot for Berta');
      expect(byKey('seat-1-waits'), findsNothing);
      expect(
        session.view.holders[1],
        isA<BotHolder>()
            .having((bot) => bot.standInFor, 'standInFor', 'Berta')
            .having((bot) => bot.spec.level, 'level', 1),
      );
      expect(carl.controller.session!.view.holders, session.view.holders);

      peripheral.reachable = true;
      for (var i = 0; i < 20 && !berta.controller.linked; i++) {
        await settle(tester, second);
      }
      await settle(tester);
      expect(labelOf(tester, 'seat-1-name'), 'Berta');
      expect(byKey('seat-1-waits'), findsNothing);
      expect((table.drops, table.rejoins), (1, 1));
      expect(berta.controller.session!.view.view.hand, isNotEmpty);
      expect(tester.takeException(), isNull);
      await end(tester);
    });

    testWidgets('E03-REQ-56: the player is back while the sheet is open: '
        'the tap on a level changes nothing and throws '
        'nothing', (tester) async {
      final (berta, _) = await pumpHost(tester);
      peripheral.reachable = false;
      radio.breakConnection(berta.central);
      await settle(tester);
      await tap(tester, 'seat-1');
      peripheral.reachable = true;
      for (var i = 0; i < 20 && !berta.controller.linked; i++) {
        await settle(tester, second);
      }
      await settle(tester);

      await tap(tester, 'stand-in-1');

      expect(tester.takeException(), isNull);
      expect(labelOf(tester, 'seat-1-name'), 'Berta');
      expect(byKey('seat-1-information'), findsNothing);
      await end(tester);
    });

    testWidgets('E03-REQ-49, E03-REQ-33: the phone whose link broke says '
        'so, and the line goes when the link is back', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(byKey('table-no-link'), findsNothing);

      host.peripheral.reachable = false;
      radio.breakConnection(central);
      await settle(tester);
      expect(byKey('table-no-link'), findsOneWidget);

      host.peripheral.reachable = true;
      for (
        var i = 0;
        i < 20 &&
            !host.controller.session!.view.holders.every(
              (holder) => holder is! HumanHolder || !holder.waiting,
            );
        i++
      ) {
        await settle(tester, second);
      }
      await settle(tester);
      expect(byKey('table-no-link'), findsNothing);
      await end(tester);
    });
  });

  group('E03-REQ-51 the way back to the table', () {
    const berta = RejoinRecord(deviceId: 'host-1', name: 'Berta');

    /// This phone joins the table of Berta, and its match starts.
    Future<TablePhone> pumpJoined(WidgetTester tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(find.byType(MatchScreen), findsOneWidget);
      return host;
    }

    testWidgets('E03-REQ-22: the app stops in a running match; the next '
        'start offers the table, and "Back to the table" shows the match '
        'with the old seat and the hand with no further '
        'tap', (tester) async {
      final host = await pumpJoined(tester);
      final hand = tester
          .widget<MatchScreen>(find.byType(MatchScreen))
          .session
          .view
          .view
          .hand;

      await pumpApp(tester);
      await settle(tester);
      expect(
        host.controller.session!.view.holders[1],
        const HumanHolder('Anna', waiting: true),
      );
      expect(byKey('rejoin-offer'), findsOneWidget);
      expect(
        find.text('You left Berta’s table while the match was running.'),
        findsOneWidget,
      );
      expect(tester.widget(byKey('rejoin-back')), isA<FilledButton>());
      expect(tester.widget(byKey('rejoin-no')), isA<OutlinedButton>());

      await tap(tester, 'rejoin-back');
      await tester.pumpAndSettle();
      final screen = tester.widget<MatchScreen>(find.byType(MatchScreen));
      expect(screen.session.seat, 1);
      expect(screen.session.view.view.hand, hand);
      expect(
        host.controller.session!.view.holders[1],
        const HumanHolder('Anna'),
      );

      // The host ends the table: the next start has nothing to offer.
      await host.leaveOn(tester);
      await pumpApp(tester);
      await settle(tester);
      expect(byKey('rejoin-offer'), findsNothing);
      await end(tester);
    });

    testWidgets('a leave in the menu keeps the offer for the next start; '
        '"No" ends it', (tester) async {
      await pumpJoined(tester);
      await leaveMatch(tester);
      await tap(tester, 'leave-yes');
      expect(byKey('new-match'), findsOneWidget);
      expect(byKey('rejoin-offer'), findsNothing);

      await pumpApp(tester);
      await settle(tester);
      await tap(tester, 'rejoin-no');
      expect(byKey('rejoin-offer'), findsNothing);
      expect(find.byType(TablesScreen), findsNothing);
      expect(storage.values.containsKey(tableRejoinKey), isFalse);

      await pumpApp(tester);
      await settle(tester);
      expect(byKey('rejoin-offer'), findsNothing);
      await end(tester);
    });

    testWidgets('the table is gone: the list says that the phone looks for '
        'it; "Back" and a new visit end the search', (tester) async {
      await storeRejoin(storage, berta);
      await hostOf(tester, 'host-2', 'Carl');
      await pumpApp(tester);
      await settle(tester);
      await tap(tester, 'rejoin-back');
      expect(textOf(tester, 'tables-rejoin'), 'Looking for Berta’s table …');
      expect(byKey('table-host-2'), findsOneWidget);
      expect(byKey('tables-none'), findsNothing);

      await tap(tester, 'tables-back');
      expect(find.byType(TablesScreen), findsNothing);
      expect(byKey('rejoin-offer'), findsNothing);
      await tap(tester, 'play-with-friends');
      expect(byKey('tables-rejoin'), findsNothing);
      await end(tester);
    });

    testWidgets('while the phone looks for the table, a tap on another '
        'table and "Create a table" work and end the '
        'search', (tester) async {
      await storeRejoin(storage, berta);
      await hostOf(tester, 'host-2', 'Carl');
      for (final (step, seat) in [('table-host-2', 1), ('table-create', 0)]) {
        await pumpApp(tester);
        await settle(tester);
        await tap(tester, 'rejoin-back');
        await tap(tester, step);
        expect(byKey('open-table'), findsOneWidget, reason: step);
        expect(plate(tester, seat).$1, 'Anna');
        await tap(tester, 'table-leave');
        expect(byKey('tables-list'), findsOneWidget);
        expect(byKey('tables-rejoin'), findsNothing, reason: step);
      }
      await end(tester);
    });

    testWidgets('the search is German on a German phone, and a record with '
        'no name has its own texts', (tester) async {
      await storeRejoin(storage, berta);
      await pumpApp(tester, locale: const Locale('de'));
      await settle(tester);
      expect(find.text('Zurück zum Tisch?'), findsOneWidget);
      expect(
        find.text(
          'Du hast den Tisch von Berta verlassen, während die Partie '
          'lief.',
        ),
        findsOneWidget,
      );
      expect(find.text('Nein'), findsOneWidget);
      await tap(tester, 'rejoin-back');
      expect(
        textOf(tester, 'tables-rejoin'),
        'Der Tisch von Berta wird gesucht …',
      );

      await storeRejoin(
        storage,
        const RejoinRecord(deviceId: 'host-1', name: ''),
      );
      await pumpApp(tester);
      await settle(tester);
      expect(
        find.text('You left a table while the match was running.'),
        findsOneWidget,
      );
      await tap(tester, 'rejoin-back');
      expect(textOf(tester, 'tables-rejoin'), 'Looking for your table …');
      await end(tester);
    });
  });

  test('AD-6: the widgets of the table hold no table host, no table joiner '
      'and no link: the controller is the one place', () {
    final widgets = [
      for (final file in Directory('lib/table').listSync().whereType<File>())
        if (!file.path.endsWith('table_controller.dart')) file,
    ];
    expect(widgets, hasLength(4));
    for (final file in widgets) {
      final source = file.readAsStringSync();
      for (final name in [
        'TableHost',
        'TableJoiner',
        'BleHostLink',
        'BleJoinerLink',
        'TableFinder',
        'ble_host_link.dart',
        'ble_joiner_link.dart',
        'table_finder.dart',
      ]) {
        expect(source, isNot(contains(name)), reason: '${file.path}: $name');
      }
    }
    // The match of a table is the match screen of the solo match.
    final screen = File('lib/table/tables_screen.dart').readAsStringSync();
    expect(screen, contains("import '../match/match_screen.dart';"));
  });

  group('INV-7 German', () {
    testWidgets('the list, the name sheet, the open table and its sheets '
        'are German on a German phone', (tester) async {
      storage = playerStorage('aaaa000000000000');
      await pumpTables(tester, locale: const Locale('de'));
      expect(textOf(tester, 'tables-title'), 'Mit Freunden spielen');
      expect(find.text('Tische in der Nähe'), findsOneWidget);
      expect(
        textOf(tester, 'tables-none'),
        'Noch kein Tisch gefunden. Die Suche läuft weiter.',
      );
      expect(find.text('Tisch eröffnen'), findsOneWidget);
      expect(find.text('Zurück'), findsOneWidget);

      await tap(tester, 'table-create');
      expect(find.text('Dein Name'), findsOneWidget);
      expect(find.text('Die anderen sehen ihn am Tisch'), findsOneWidget);
      expect(find.text('Weiter'), findsOneWidget);
      await tester.enterText(byKey('name-field'), 'Anna');
      await tester.pump();
      await tap(tester, 'name-confirm');

      expect(plate(tester, 0), ('Anna', 'du'));
      expect(plate(tester, 1), ('Bot: Regeln', 'Gegner'));
      expect(plate(tester, 2), ('Bot: Regeln', 'dein Partner'));
      expect(textOf(tester, 'table-target-text'), 'Zielpunkte: 1000');
      expect(find.text('Partie starten'), findsOneWidget);
      expect(find.text('Verlassen'), findsOneWidget);
      expect(
        textOf(tester, 'table-hint'),
        'Tippe auf einen Platz, um ihn zu ändern.',
      );

      await tap(tester, 'table-seat-2');
      await tap(tester, 'seat-level-3');
      await tap(tester, 'table-seat-2');
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Suche, stark');
      expect(
        textOf(tester, 'seat-sheet-plays'),
        'Zweite Suchstufe mit eigenen Grenzen',
      );
      expect(
        textOf(tester, 'seat-sheet-information'),
        'Er sieht nur, was ein Spieler auf diesem Platz sieht.',
      );
      expect(
        textOf(tester, 'seat-sheet-limits'),
        'Höchstens 200 Verteilungen und 4 s pro Zug.',
      );
      expect(find.text('Bot-Stufe'), findsOneWidget);
      expect(find.text('Tauschen mit'), findsOneWidget);
      await end(tester);
    });
  });

  group('review', () {
    testWidgets('the chosen level of the seat sheet closes the sheet and '
        'changes nothing', (tester) async {
      await pumpTables(tester);
      await tap(tester, 'table-create');
      await tap(tester, 'table-seat-2');
      await tap(tester, 'seat-level-1');
      expect(byKey('seat-sheet'), findsNothing);
      expect(plate(tester, 2), ('Bot: Rules', 'your partner'));
      await end(tester);
    });

    testWidgets('a seat sheet closes when the seating changes: no sheet '
        'shows a seat that is another one now', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      await tap(tester, 'table-seat-2');
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Rules');

      // The host moves this player to the seat of the sheet.
      host.controller.swapSeats(1, 2);
      await settle(tester);
      await tester.pumpAndSettle();
      expect(byKey('seat-sheet'), findsNothing);
      expect(plate(tester, 2), ('Anna', 'you'));
      await end(tester);
    });

    testWidgets('a change of a level or of the target points leaves a seat '
        'sheet of a joiner open', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      await tap(tester, 'table-seat-2');

      host.controller.setLevel(2, host.controller.levels[0]);
      host.controller.setTargetPoints(500);
      await settle(tester);
      await tester.pumpAndSettle();
      expect(textOf(tester, 'seat-sheet-title'), 'Bot: Random');
      await tap(tester, 'seat-sheet-close');
      await end(tester);
    });

    testWidgets('"Try again" has its own place under "Back", so no button '
        'moves when it comes or goes, and it is not there while the '
        'search starts', (tester) async {
      await hostOf(tester, 'host-1', 'Berta');
      peripheral.state = HostingState.bluetoothOff;
      await pumpTables(tester);
      expect(byKey('table-try-again'), findsOneWidget);
      final create = tester.getRect(byKey('table-create'));
      final back = tester.getRect(byKey('tables-back'));
      expect(
        tester.getRect(byKey('table-try-again')).top,
        greaterThan(back.bottom),
      );

      // The phone asks for the permission: the search starts.
      peripheral.state = HostingState.ready;
      final answer = Completer<void>();
      central.holdPermissions = answer.future;
      await tap(tester, 'table-try-again');
      expect(byKey('table-try-again'), findsNothing);
      expect(tester.getRect(byKey('table-create')), create);
      expect(tester.getRect(byKey('tables-back')), back);

      answer.complete();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(byKey('table-try-again'), findsNothing);
      expect(byKey('table-host-1'), findsOneWidget);
      expect(tester.getRect(byKey('table-create')), create);
      expect(tester.getRect(byKey('tables-back')), back);
      await end(tester);
    });

    testWidgets('INV-2: in a match on the phone of a joiner a tap on a bot '
        'seat names the level and the information of the bot '
        'specification of the host', (tester) async {
      final host = await hostOf(tester, 'host-1', 'Berta');
      host.controller.setLevel(3, host.controller.levels[3]);
      await pumpTables(tester);
      await tap(tester, 'table-host-1');
      host.controller.startMatch();
      await settle(tester);
      await tester.pumpAndSettle();
      expect(find.byType(MatchScreen), findsOneWidget);

      await tester.tap(byKey('seat-3'));
      await tester.pumpAndSettle();
      expect(
        find.descendant(
          of: byKey('seat-3-information'),
          matching: find.textContaining('Search, strong'),
        ),
        findsOneWidget,
      );
      expect(
        find.descendant(
          of: byKey('seat-3-information'),
          matching: find.textContaining('sees only what a player'),
        ),
        findsOneWidget,
      );
      await tester.tapAt(const Offset(5, 5));
      await tester.pumpAndSettle();
      await end(tester);
    });
  });
}
