import 'dart:io';

import 'package:flutter_test/flutter_test.dart';

/// The names of the permissions that [manifest] asks for.
Set<String> permissionsOf(String manifest) => {
  for (final match in RegExp(
    r'<uses-permission\s+android:name="android\.permission\.(\w+)"',
  ).allMatches(manifest))
    match.group(1)!,
};

void main() {
  // The check of the merged manifest in the release APK is a step of CI.
  // This test reads the manifest of the app that goes into it.
  final manifest = File('android/app/src/main/AndroidManifest.xml')
      .readAsStringSync();

  test('INV-3, E03-REQ-31 the manifest of the release asks for the Bluetooth '
      'permissions and for no network', () {
    expect(permissionsOf(manifest), {
      'BLUETOOTH_CONNECT',
      'BLUETOOTH_ADVERTISE',
      'BLUETOOTH_SCAN',
      'BLUETOOTH',
      'BLUETOOTH_ADMIN',
      'ACCESS_COARSE_LOCATION',
      'ACCESS_FINE_LOCATION',
    });
  });

  test('the permissions of Android 11 and older end there, and the scan is '
      'not for the location', () {
    for (final (permission, lastSdk) in [
      ('BLUETOOTH', 30),
      ('BLUETOOTH_ADMIN', 30),
      ('ACCESS_COARSE_LOCATION', 28),
      ('ACCESS_FINE_LOCATION', 30),
    ]) {
      expect(
        manifest,
        contains(
          'android:name="android.permission.$permission" '
          'android:maxSdkVersion="$lastSdk"',
        ),
      );
    }
    expect(
      manifest,
      contains(
        'android:name="android.permission.BLUETOOTH_SCAN" '
        'android:usesPermissionFlags="neverForLocation"',
      ),
    );
  });

  test('E03-REQ-31 the iOS app says why it uses Bluetooth', () {
    final plist = File('ios/Runner/Info.plist').readAsStringSync();
    for (final key in [
      'NSBluetoothAlwaysUsageDescription',
      'NSBluetoothPeripheralUsageDescription',
    ]) {
      expect(
        plist,
        matches(RegExp('<key>$key</key>\\s*<string>[^<]+</string>')),
      );
    }
  });
}
