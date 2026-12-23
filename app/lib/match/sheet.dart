import 'package:material_ui/material_ui.dart';

import '../l10n/app_localizations.dart';
import '../look.dart';

/// A paper sheet over the table that only shows something: a cross at the
/// top right closes it, and a tap beside it too. The [child] draws its own
/// title and leaves [cross] free beside it.
class ShowSheet extends StatelessWidget {
  const ShowSheet({
    super.key,
    required this.closeKey,
    required this.maxWidth,
    required this.child,
  });

  /// The width that the cross needs at the right end of the title.
  static const double cross = 36;

  final Key closeKey;
  final double maxWidth;
  final Widget child;

  @override
  Widget build(BuildContext context) => Dialog(
    // A phone in landscape is low: a sheet may use most of the screen.
    insetPadding: const EdgeInsets.symmetric(horizontal: 12, vertical: 8),
    child: ConstrainedBox(
      constraints: BoxConstraints(maxWidth: maxWidth),
      child: Stack(
        children: [
          Padding(
            padding: const EdgeInsets.fromLTRB(18, 12, 18, 14),
            child: child,
          ),
          Positioned(
            top: 4,
            right: 4,
            child: IconButton(
              key: closeKey,
              color: Look.ink,
              tooltip: AppLocalizations.of(context).close,
              onPressed: () => Navigator.of(context).pop(),
              icon: const Icon(Icons.close),
            ),
          ),
        ],
      ),
    ),
  );
}
