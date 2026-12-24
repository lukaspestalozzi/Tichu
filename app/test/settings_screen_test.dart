import 'dart:async';
import 'dart:convert';

import 'package:flutter/rendering.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';
import 'package:tichu_app/app.dart';
import 'package:tichu_app/app_log.dart';
import 'package:tichu_app/ble/bluetooth_parts.dart';
import 'package:tichu_app/bot_levels.dart';
import 'package:tichu_app/l10n/app_localizations.dart';
import 'package:tichu_app/look.dart';
import 'package:tichu_app/settings.dart';
import 'package:tichu_app/settings_screen.dart';
import 'package:tichu_app/solo.dart';
import 'package:tichu_app/storage.dart';
import 'package:tichu_table/tichu_table.dart' show TableSnapshot;

import 'ble/fake_ble.dart';
import 'support.dart';
import 'table/table_support.dart';

/// The settings screen (story 2 of E04): the language, the memory helper,
/// the player name and the way to the app log.
void main() {
  late FakeRadio radio;

  /// Stored settings with [language] and the switch of the memory [helper].
  String stored({String? language, bool helper = true}) => jsonEncode({
    'schema': 1,
    'language': language,
    'memoryHelper': helper,
    'seatLevels': [1, 1, 1],
    'limits': <String, Object?>{},
    'targetPoints': 1000,
  });

  setUp(() => radio = FakeRadio());

  /// Starts a new app on [storage]. [locale] stands for the language of the
  /// phone; with null the app asks the test phone.
  Future<void> pumpApp(
    WidgetTester tester,
    AppStorage storage, {
    Locale? locale = const Locale('en'),
    bool bluetooth = false,
  }) async {
    await tester.runAsync(loadPhoneFont);
    tester.view.physicalSize = phoneSize;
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
        bluetooth: bluetooth
            ? BluetoothParts(
                peripheral: radio.peripheral('this-phone'),
                central: radio.central('this-phone'),
                keepScreenOn: (_) async {},
              )
            : null,
      ),
    );
    await tester.pumpAndSettle();
  }

  Future<void> tap(WidgetTester tester, String key) async {
    await tester.tap(byKey(key));
    await tester.pumpAndSettle();
    await settle(tester);
  }

  /// The text on the button with [key].
  String buttonText(WidgetTester tester, String key) => tester
      .widget<Text>(
        find.descendant(of: byKey(key), matching: find.byType(Text)),
      )
      .data!;

  /// The one language choice that is chosen on the settings screen.
  String chosenLanguage(WidgetTester tester) => [
    for (final id in ['phone', 'en', 'de'])
      if (find
          .descendant(
            of: byKey('language-$id'),
            matching: find.byIcon(Icons.radio_button_checked),
          )
          .evaluate()
          .isNotEmpty)
        id,
  ].single;

  bool switchOn(WidgetTester tester) =>
      tester.widget<Switch>(byKey('memory-helper-switch')).value;

  Map<String, Object?> storedSettings(MemoryStorage storage) =>
      jsonDecode(storage.values[settingsKey]!) as Map<String, Object?>;

  Iterable<String> linesSince(int before, String text) =>
      appLog.lines.skip(before).where((line) => line.contains(text));

  group('E04-REQ-10 the way to the settings', () {
    testWidgets('the button "Settings" opens the settings screen in each '
        'state of the home screen, and "Back" leads home', (tester) async {
      TableSnapshot? match;
      newSoloSession((
        bots: {for (final place in botSeatPlaces) place: rulesBotLevel},
        targetPoints: soloTargetPoints,
      ), (snapshot) => match = snapshot).dispose();
      for (final saved in [null, jsonEncode(match!.toJson()), 'x']) {
        for (final bluetooth in [false, true]) {
          await pumpApp(
            tester,
            MemoryStorage({savedSoloMatchKey: ?saved}),
            bluetooth: bluetooth,
          );
          expect(buttonText(tester, 'open-settings'), 'Settings');
          await tap(tester, 'open-settings');
          expect(byKey('settings-screen'), findsOneWidget);
          await tap(tester, 'settings-back');
          expect(byKey('settings-screen'), findsNothing);
          expect(byKey('new-match'), findsOneWidget);
        }
      }
    });

    testWidgets('a tap before the settings are read waits for them, also 2 '
        'taps', (tester) async {
      final storage = TestStorage({settingsKey: stored(helper: false)});
      final gate = storage.gates[settingsKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      await tap(tester, 'open-settings');
      expect(byKey('settings-screen'), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      expect(switchOn(tester), isFalse);
      await tap(tester, 'settings-back');
      expect(byKey('settings-screen'), findsNothing);
    });
  });

  group('the language', () {
    testWidgets('E04-REQ-11, E04-REQ-12, E04-REQ-09, E04-REQ-26: "Deutsch" '
        'on an English phone: the screen is German in the next frame, the '
        'home screen too, and a new app is German', (tester) async {
      final storage = MemoryStorage();
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      expect(chosenLanguage(tester), 'phone');
      expect(textOf(tester, 'settings-title'), 'Settings');
      expect(textOf(tester, 'language-en-name'), 'English');
      expect(textOf(tester, 'language-de-name'), 'Deutsch');
      expect(storage.values, isEmpty);

      await tester.tap(byKey('language-de'));
      await tester.pump();
      expect(textOf(tester, 'settings-title'), 'Einstellungen');
      expect(textOf(tester, 'language-phone-name'), 'Telefonsprache');
      expect(textOf(tester, 'language-en-name'), 'English');
      expect(textOf(tester, 'language-de-name'), 'Deutsch');
      expect(buttonText(tester, 'settings-back'), 'Zurück');
      expect(find.text('Settings'), findsNothing);
      expect(chosenLanguage(tester), 'de');
      await tester.pumpAndSettle();
      expect(storedSettings(storage)['language'], 'de');
      await tap(tester, 'settings-back');
      expect(buttonText(tester, 'new-match'), 'Neue Partie');

      await pumpApp(tester, storage);
      expect(buttonText(tester, 'new-match'), 'Neue Partie');
      await tap(tester, 'open-settings');
      expect(chosenLanguage(tester), 'de');

      // E04-REQ-11, E04-REQ-13: back to the language of the phone.
      await tester.tap(byKey('language-phone'));
      await tester.pump();
      expect(textOf(tester, 'settings-title'), 'Settings');
      await tester.pumpAndSettle();
      expect(storedSettings(storage).containsKey('language'), isTrue);
      expect(storedSettings(storage)['language'], isNull);
    });

    testWidgets('E04-REQ-13: the phone language is German on a German phone '
        'and English on every other; "English" is English on a German '
        'phone', (tester) async {
      addTearDown(tester.platformDispatcher.clearLocalesTestValue);
      for (final (phone, title) in [
        ('de', 'Einstellungen'),
        ('en', 'Settings'),
        ('fr', 'Settings'),
      ]) {
        tester.platformDispatcher.localesTestValue = [
          Locale(phone),
          const Locale('de'),
        ];
        await pumpApp(tester, MemoryStorage(), locale: null);
        await tap(tester, 'open-settings');
        expect(textOf(tester, 'settings-title'), title, reason: phone);
        expect(chosenLanguage(tester), 'phone');
        await tap(tester, 'language-en');
        expect(textOf(tester, 'settings-title'), 'Settings', reason: phone);
        await tap(tester, 'language-phone');
        expect(textOf(tester, 'settings-title'), title, reason: phone);
      }
    });

    testWidgets('E04-REQ-26: a storage that fails at the read leaves the '
        'phone language', (tester) async {
      final storage = TestStorage({settingsKey: stored(language: 'en')})
        ..failing.add(settingsKey);
      await pumpApp(tester, storage, locale: const Locale('de'));
      expect(buttonText(tester, 'new-match'), 'Neue Partie');
      expect(tester.takeException(), isNull);
    });
  });

  group('the memory helper', () {
    testWidgets('E04-REQ-14, E04-REQ-09: the switch goes off with its line '
        'of text, the storage has it, and a new app shows it '
        'off', (tester) async {
      final storage = MemoryStorage();
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      expect(switchOn(tester), isTrue);
      expect(
        textOf(tester, 'memory-helper-text'),
        '"Tricks" shows every finished trick and what is still out.',
      );
      await tap(tester, 'memory-helper-switch');
      expect(switchOn(tester), isFalse);
      expect(
        textOf(tester, 'memory-helper-text'),
        '"Tricks" shows the last finished trick only.',
      );
      expect(storedSettings(storage)['memoryHelper'], isFalse);

      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      expect(switchOn(tester), isFalse);
      await tap(tester, 'memory-helper-switch');
      expect(switchOn(tester), isTrue);
      expect(storedSettings(storage)['memoryHelper'], isTrue);
    });

    testWidgets('a write that throws: the choices hold for this run of the '
        'app, one log line for each', (tester) async {
      final storage = TestStorage();
      await pumpApp(tester, storage);
      storage.failing.add('write');
      final before = appLog.lines.length;
      await tap(tester, 'open-settings');
      await tap(tester, 'memory-helper-switch');
      expect(linesSince(before, 'settings: '), hasLength(1));
      await tap(tester, 'language-de');
      expect(linesSince(before, 'settings: '), hasLength(2));
      await tap(tester, 'settings-back');
      await tap(tester, 'open-settings');
      expect(switchOn(tester), isFalse);
      expect(chosenLanguage(tester), 'de');
      expect(tester.takeException(), isNull);
    });
  });

  testWidgets('a screen reader hears the choices and the switch with their '
      'names and states', (tester) async {
    final semantics = tester.ensureSemantics();
    await pumpApp(tester, MemoryStorage());
    await tap(tester, 'open-settings');
    for (final (id, name, chosen) in [
      ('phone', 'Phone language', true),
      ('en', 'English', false),
      ('de', 'Deutsch', false),
    ]) {
      expect(
        tester.getSemantics(byKey('language-$id')),
        isSemantics(
          label: name,
          isChecked: chosen,
          isInMutuallyExclusiveGroup: true,
          hasTapAction: true,
        ),
      );
    }
    final helper = tester.getSemantics(byKey('memory-helper-switch'));
    expect(
      helper,
      isSemantics(hasToggledState: true, isToggled: true, hasTapAction: true),
    );
    expect(helper.label, contains('Memory helper'));
    semantics.dispose();
  });

  group('the player name', () {
    const id = 'aaaa000000000000';

    Future<void> change(WidgetTester tester, String name) async {
      await tap(tester, 'settings-change-name');
      await tester.enterText(byKey('name-field'), name);
      await tester.pump();
      await tap(tester, 'name-confirm');
    }

    testWidgets('E04-REQ-16: no stored name: the line says so, "Change" '
        'opens the empty name sheet, and the new name is on the screen and in '
        'the storage', (tester) async {
      final storage = MemoryStorage();
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      expect(textOf(tester, 'settings-name'), 'No name yet');
      await tap(tester, 'settings-change-name');
      expect(byKey('name-sheet'), findsOneWidget);
      final field = tester.widget<TextField>(byKey('name-field'));
      expect(field.controller!.text, isEmpty);
      // The sheet closes with no name: nothing changes.
      await tester.tapAt(const Offset(5, 350));
      await tester.pumpAndSettle();
      expect(textOf(tester, 'settings-name'), 'No name yet');
      expect(storage.values, isEmpty);
      await change(tester, ' Anna ');
      expect(textOf(tester, 'settings-name'), 'Anna');
      expect(storedPlayer(storage)!.name, 'Anna');
    });

    testWidgets('E04-REQ-16: a stored name is in the field; with 0 or 17 '
        'characters the button of the sheet is off', (tester) async {
      await pumpApp(tester, playerStorage(id, 'Anna'));
      await tap(tester, 'open-settings');
      expect(textOf(tester, 'settings-name'), 'Anna');
      await tap(tester, 'settings-change-name');
      final field = tester.widget<TextField>(byKey('name-field'));
      expect(field.controller!.text, 'Anna');
      bool on() =>
          tester.widget<FilledButton>(byKey('name-confirm')).onPressed != null;
      expect(on(), isTrue);
      await tester.enterText(byKey('name-field'), '');
      await tester.pump();
      expect(on(), isFalse);
      // The field takes no 17th character, so the text comes from the code.
      field.controller!.text = 'A' * 17;
      field.onChanged!('A' * 17);
      await tester.pump();
      expect(on(), isFalse);
    });

    testWidgets('E04-REQ-16, E04-REQ-17: "Anna" becomes "Berta": the screen '
        'and the host seat of the next table have the new name, and the player '
        'id stays', (tester) async {
      final storage = playerStorage(id, 'Anna');
      await pumpApp(tester, storage, bluetooth: true);
      await tap(tester, 'open-settings');
      await change(tester, 'Berta');
      expect(textOf(tester, 'settings-name'), 'Berta');
      expect(storedPlayer(storage), (id: id, name: 'Berta'));
      await tap(tester, 'settings-back');
      await tap(tester, 'play-with-friends');
      await tap(tester, 'table-create');
      expect(byKey('name-sheet'), findsNothing);
      expect(textOf(tester, 'table-seat-0-name'), 'Berta');
      expect(storedPlayer(storage), (id: id, name: 'Berta'));
      await tester.pumpWidget(const SizedBox());
      await settle(tester);
      await settle(tester);
    });

    testWidgets('a write that throws: the screen keeps the old name, one log '
        'line, and the next change works', (tester) async {
      final storage = TestStorage({playerRecordKey: playerText(id, 'Anna')});
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      storage.failing.add('write');
      final before = appLog.lines.length;
      await change(tester, 'Berta');
      expect(textOf(tester, 'settings-name'), 'Anna');
      expect(appLog.lines.skip(before), hasLength(1));
      expect(linesSince(before, 'player name'), hasLength(1));
      expect(tester.takeException(), isNull);
      storage.failing.clear();
      await change(tester, 'Berta');
      expect(textOf(tester, 'settings-name'), 'Berta');
    });

    testWidgets('a storage that is slow: the line is empty until the name is '
        'read, and "Change" waits for it, also for 2 taps', (tester) async {
      final storage = TestStorage({playerRecordKey: playerText(id, 'Anna')});
      final gate = storage.gates[playerRecordKey] = Completer<void>();
      await pumpApp(tester, storage);
      await tap(tester, 'open-settings');
      expect(textOf(tester, 'settings-name'), isEmpty);
      await tap(tester, 'settings-change-name');
      await tap(tester, 'settings-change-name');
      expect(byKey('name-sheet'), findsNothing);
      gate.complete();
      await tester.pumpAndSettle();
      expect(textOf(tester, 'settings-name'), 'Anna');
      expect(byKey('name-sheet'), findsOneWidget);
      expect(
        tester.widget<TextField>(byKey('name-field')).controller!.text,
        'Anna',
      );
    });
  });

  testWidgets('E04-REQ-18: "App log" opens the lines of the app log, and '
      '"Back" leads to the settings', (tester) async {
    await pumpApp(tester, MemoryStorage());
    appLog.add('the newest line of the test');
    await tap(tester, 'open-settings');
    expect(buttonText(tester, 'settings-log'), 'App log');
    await tap(tester, 'settings-log');
    expect(byKey('log-screen'), findsOneWidget);
    expect(
      find.textContaining('the newest line of the test').hitTestable(),
      findsOneWidget,
    );
    await tap(tester, 'log-back');
    expect(byKey('log-screen'), findsNothing);
    expect(byKey('settings-screen'), findsOneWidget);
  });

  group('E04-REQ-25: the build number', () {
    Future<void> pumpScreen(
      WidgetTester tester,
      String locale, {
      int? buildNumber,
      Size size = phoneSize,
    }) async {
      await tester.runAsync(loadPhoneFont);
      tester.view.physicalSize = size;
      tester.view.devicePixelRatio = 1;
      addTearDown(tester.view.reset);
      final storage = MemoryStorage();
      final store = SettingsStore(storage, levels: appBotLevels);
      addTearDown(store.dispose);
      await tester.pumpWidget(
        MaterialApp(
          key: UniqueKey(),
          locale: Locale(locale),
          localizationsDelegates: AppLocalizations.localizationsDelegates,
          supportedLocales: AppLocalizations.supportedLocales,
          theme: woodTheme,
          home: SettingsScreen(
            store: store,
            storage: storage,
            buildNumber: buildNumber,
          ),
        ),
      );
      await tester.pumpAndSettle();
    }

    testWidgets('the settings screen names the CI run that built the app, in '
        'both languages', (tester) async {
      for (final locale in ['en', 'de']) {
        await pumpScreen(tester, locale, buildNumber: 123);
        expect(textOf(tester, 'settings-build'), 'Build 123');
        // A large number has no separator: it is the number of the run.
        await pumpScreen(tester, locale, buildNumber: 12345);
        expect(textOf(tester, 'settings-build'), 'Build 12345');
      }
    });

    testWidgets('a long build number fits a small phone with a large font, '
        'on one line', (tester) async {
      tester.platformDispatcher.textScaleFactorTestValue = 2;
      addTearDown(tester.platformDispatcher.clearTextScaleFactorTestValue);
      for (final locale in ['en', 'de']) {
        await pumpScreen(
          tester,
          locale,
          buildNumber: 1234567,
          size: const Size(568, 320),
        );
        expect(tester.takeException(), isNull);
        final line = tester.renderObject<RenderParagraph>(
          byKey('settings-build'),
        );
        expect(line.text.toPlainText(), 'Build 1234567');
        expect(line.didExceedMaxLines, isFalse);
        expect(
          line.getMinIntrinsicWidth(double.infinity),
          lessThanOrEqualTo(line.constraints.maxWidth),
        );
        expect(
          tester.getRect(byKey('settings-build')).bottom,
          lessThanOrEqualTo(320),
        );
      }
    });

    testWidgets('a build with no number says that it is a local build', (
      tester,
    ) async {
      await pumpScreen(tester, 'en');
      expect(textOf(tester, 'settings-build'), 'Local build');
      await pumpScreen(tester, 'de');
      expect(textOf(tester, 'settings-build'), 'Lokaler Build');
    });

    testWidgets('the app passes the number of its build: a test build has '
        'none', (tester) async {
      await pumpApp(tester, MemoryStorage());
      await tap(tester, 'open-settings');
      expect(textOf(tester, 'settings-build'), 'Local build');
    });
  });
}
