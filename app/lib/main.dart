import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';
import 'package:wakelock_plus/wakelock_plus.dart';

import 'app.dart';
import 'ble/universal_ble_ports.dart';
import 'link_test/link_test_screen.dart';
import 'look.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  // The match screen has a landscape layout only. The manifest of Android
  // and the Info.plist of iOS say the same.
  await SystemChrome.setPreferredOrientations([
    DeviceOrientation.landscapeLeft,
    DeviceOrientation.landscapeRight,
  ]);
  // The table needs the full height of the phone.
  await SystemChrome.setEnabledSystemUIMode(SystemUiMode.immersiveSticky);
  registerFontLicences();
  runApp(
    TichuApp(
      // The link test (E03-REQ-35) gets the Bluetooth radio and the wake
      // lock of the phone.
      linkTest: LinkTestParts(
        peripheral: UniversalBlePeripheralPort(),
        central: UniversalBleCentralPort(),
        keepScreenOn: (on) => WakelockPlus.toggle(enable: on),
      ),
    ),
  );
}
