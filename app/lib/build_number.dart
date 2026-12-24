import 'l10n/app_localizations.dart';

const int _fromBuild = int.fromEnvironment('BUILD_NUMBER');

/// The number of the CI run that built the app (E04-REQ-25): the build
/// passes it as `--dart-define=BUILD_NUMBER=<number>`, and it is also the
/// version code of the APK. Null for a build with no number, or with a
/// value that is no number above 0.
const int? ciBuildNumber = _fromBuild > 0 ? _fromBuild : null;

/// The line of the settings screen that names the build [number].
String buildText(AppLocalizations l10n, int? number) =>
    number == null ? l10n.settingsLocalBuild : l10n.settingsBuild(number);
