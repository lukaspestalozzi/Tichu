import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'app.dart';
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
  runApp(const TichuApp());
}
