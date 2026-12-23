import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

/// The look of the app: a wooden table with cards and names on it, and
/// white paper for everything to read or answer. The design is in
/// `design/DESIGN.md` of the epic E05; no other file names a colour or a
/// font.

/// The colours of the design.
abstract final class Look {
  static const Color wood = Color(0xFF5A4638);
  static const Color onWood = Color(0xFFF4EEE4);
  static const Color paper = Color(0xFFFDFCF8);
  static const Color ink = Color(0xFF23262B);

  /// The main button and the seat at turn.
  static const Color ochre = Color(0xFFCFA53A);

  /// The back of a card and a chosen radio.
  static const Color ochreDark = Color(0xFFA97F1F);

  /// The open wish, on the wood.
  static const Color wish = Color(0xFFE9C25C);

  /// The cards of the own hand in an overview.
  static const Color ownHand = Color(0xFFEED9A0);

  /// The lines of a table on paper.
  static const Color line = Color(0xFFD9D5C8);

  /// The edge of a card and of an open radio.
  static const Color edge = Color(0xFFC9C5B8);
  static const Color edgeDark = Color(0xFF8D897D);

  static const Color jade = Color(0xFF2C6E55);
  static const Color sword = Color(0xFF2B2D33);
  static const Color pagoda = Color(0xFF35648F);
  static const Color star = Color(0xFFA93C37);

  /// Lies on a card that cannot be played now.
  static const Color dim = Color(0x66807D78);

  static const Color cardShadow = Color(0x59000000);

  static const Color sheetShadow = Color(0x73000000);

  /// The table behind a sheet that asks something.
  static const Color shade = Color(0x7319110C);

  /// The font of every text.
  static const String font = 'Alegreya Sans';

  /// The font of the ranks on the cards, of titles and of "Tichu".
  static const String brush = 'Reggae One';
}

/// The theme of what lies on the wood.
final ThemeData woodTheme = _theme(
  const ColorScheme.dark(
    primary: Look.ochre,
    onPrimary: Look.ink,
    primaryContainer: Look.ochre,
    onPrimaryContainer: Look.ink,
    secondary: Look.ochre,
    onSecondary: Look.ink,
    surface: Look.wood,
    onSurface: Look.onWood,
    onSurfaceVariant: Look.onWood,
    outline: Look.onWood,
    outlineVariant: Look.onWood,
    error: Look.wish,
    onError: Look.ink,
  ),
);

/// The theme of a paper sheet, see [OnPaper].
final ThemeData paperTheme = _theme(
  const ColorScheme.light(
    primary: Look.ochreDark,
    onPrimary: Look.ink,
    primaryContainer: Look.ownHand,
    onPrimaryContainer: Look.ink,
    secondary: Look.ochreDark,
    onSecondary: Look.ink,
    surface: Look.paper,
    onSurface: Look.ink,
    onSurfaceVariant: Look.ink,
    surfaceContainerLow: Look.paper,
    surfaceContainer: Look.paper,
    surfaceContainerHigh: Look.paper,
    outline: Look.edgeDark,
    outlineVariant: Look.line,
    error: Look.ink,
    onError: Look.paper,
  ),
);

ThemeData _theme(ColorScheme colors) {
  final base = ThemeData(
    colorScheme: colors,
    fontFamily: Look.font,
    scaffoldBackgroundColor: Look.wood,
    visualDensity: VisualDensity.compact,
  );
  final text = base.textTheme;
  final brush = TextStyle(
    fontFamily: Look.brush,
    fontWeight: FontWeight.w400,
    color: colors.onSurface,
  );
  const label = TextStyle(
    fontFamily: Look.font,
    fontSize: 16,
    fontWeight: FontWeight.w700,
  );
  const shape = RoundedRectangleBorder(
    borderRadius: BorderRadius.all(Radius.circular(6)),
  );
  const padding = WidgetStatePropertyAll<EdgeInsetsGeometry>(
    EdgeInsets.symmetric(horizontal: 14),
  );
  // A button that is not the main one, and the main button when it is off:
  // an outline on the ground.
  BorderSide outline(Set<WidgetState> states) => BorderSide(
    width: 1.8,
    color: states.contains(WidgetState.disabled)
        ? colors.onSurface.withValues(alpha: 0.55)
        : colors.onSurface,
  );
  Color faint(Set<WidgetState> states) => colors.onSurface.withValues(
    alpha: states.contains(WidgetState.disabled) ? 0.55 : 1,
  );
  return base.copyWith(
    textTheme: text.copyWith(
      displayMedium: text.displayMedium?.merge(brush),
      titleLarge: text.titleLarge
          ?.merge(brush)
          .copyWith(fontSize: 23, height: 1.2),
      titleMedium: text.titleMedium
          ?.merge(brush)
          .copyWith(fontSize: 19, height: 1.2),
      titleSmall: text.titleSmall?.copyWith(
        fontSize: 16,
        height: 1.2,
        fontWeight: FontWeight.w700,
      ),
      bodyLarge: text.bodyLarge?.copyWith(fontSize: 17, letterSpacing: 0),
      bodyMedium: text.bodyMedium?.copyWith(fontSize: 15, letterSpacing: 0),
      bodySmall: text.bodySmall?.copyWith(
        fontSize: 13,
        height: 1.1,
        letterSpacing: 0,
      ),
    ),
    filledButtonTheme: FilledButtonThemeData(
      style: ButtonStyle(
        padding: padding,
        shape: const WidgetStatePropertyAll(shape),
        textStyle: const WidgetStatePropertyAll(label),
        backgroundColor: WidgetStateProperty.resolveWith(
          (states) => states.contains(WidgetState.disabled)
              ? const Color(0x00000000)
              : Look.ochre,
        ),
        foregroundColor: WidgetStateProperty.resolveWith(
          (states) =>
              states.contains(WidgetState.disabled) ? faint(states) : Look.ink,
        ),
        side: WidgetStateProperty.resolveWith(
          (states) => states.contains(WidgetState.disabled)
              ? outline(states)
              : BorderSide.none,
        ),
      ),
    ),
    outlinedButtonTheme: OutlinedButtonThemeData(
      style: ButtonStyle(
        padding: padding,
        shape: const WidgetStatePropertyAll(shape),
        textStyle: const WidgetStatePropertyAll(label),
        foregroundColor: WidgetStateProperty.resolveWith(faint),
        side: WidgetStateProperty.resolveWith(outline),
      ),
    ),
    textButtonTheme: TextButtonThemeData(
      style: ButtonStyle(
        shape: const WidgetStatePropertyAll(shape),
        textStyle: const WidgetStatePropertyAll(label),
        foregroundColor: WidgetStateProperty.resolveWith(faint),
      ),
    ),
    dialogTheme: DialogThemeData(
      backgroundColor: Look.paper,
      barrierColor: Look.shade,
      shape: const RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(4)),
      ),
      titleTextStyle: brush.copyWith(fontSize: 21, color: Look.ink),
      contentTextStyle: const TextStyle(
        fontFamily: Look.font,
        fontSize: 17,
        color: Look.ink,
      ),
    ),
    // A menu is paper on both grounds.
    popupMenuTheme: const PopupMenuThemeData(
      color: Look.paper,
      shape: RoundedRectangleBorder(
        borderRadius: BorderRadius.all(Radius.circular(4)),
      ),
      labelTextStyle: WidgetStatePropertyAll(
        TextStyle(
          fontFamily: Look.font,
          fontSize: 16,
          fontWeight: FontWeight.w500,
          color: Look.ink,
        ),
      ),
    ),
  );
}

/// The wooden table: the ground of every screen.
class Wood extends StatelessWidget {
  const Wood({super.key, required this.child});

  static const AssetImage image = AssetImage('assets/images/walnut.webp');

  final Widget child;

  @override
  Widget build(BuildContext context) => DecoratedBox(
    decoration: const BoxDecoration(
      color: Look.wood,
      image: DecorationImage(image: image, fit: BoxFit.cover),
    ),
    // The answer of a button to a tap shows on the wood, not under it.
    child: Material(type: MaterialType.transparency, child: child),
  );
}

/// The words "Tichu" and "Grand Tichu" on a button.
const TextStyle brushLabel = TextStyle(
  fontFamily: Look.brush,
  fontSize: 17,
  fontWeight: FontWeight.w400,
);

/// The paper of a sheet that lies free on the wood.
const BoxDecoration sheetDecoration = BoxDecoration(
  color: Look.paper,
  borderRadius: BorderRadius.all(Radius.circular(4)),
  boxShadow: [
    BoxShadow(color: Look.sheetShadow, offset: Offset(0, 3), blurRadius: 10),
  ],
);

/// Gives [child] the theme of a paper sheet. The child draws the sheet
/// itself: a dialog, or a box in the surface colour.
class OnPaper extends StatelessWidget {
  const OnPaper({super.key, required this.child});

  final Widget child;

  @override
  Widget build(BuildContext context) => Theme(
    data: paperTheme,
    child: DefaultTextStyle.merge(
      style: const TextStyle(color: Look.ink),
      child: child,
    ),
  );
}

/// Shows a dialog on a paper sheet. A dialog is outside the match screen: it
/// limits the font of the phone itself, as the screen does.
Future<T?> showPaper<T>(BuildContext context, WidgetBuilder builder) =>
    showDialog<T>(
      context: context,
      builder: (context) => MediaQuery.withClampedTextScaling(
        maxScaleFactor: 1.15,
        child: OnPaper(child: Builder(builder: builder)),
      ),
    );

/// Adds the licences of the fonts to the licences of the app.
void registerFontLicences() => LicenseRegistry.addLicense(() async* {
  for (final (font, file) in const [
    (Look.brush, 'ReggaeOne-OFL'),
    (Look.font, 'AlegreyaSans-OFL'),
  ]) {
    yield LicenseEntryWithLineBreaks([
      font,
    ], await rootBundle.loadString('assets/fonts/$file.txt'));
  }
});
