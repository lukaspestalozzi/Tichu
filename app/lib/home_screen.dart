import 'package:material_ui/material_ui.dart';

import 'app.dart';
import 'l10n/app_localizations.dart';
import 'match/match_screen.dart';

/// The first screen: it starts a solo match.
class HomeScreen extends StatelessWidget {
  const HomeScreen({super.key, required this.newSession});

  final SessionFactory newSession;

  @override
  Widget build(BuildContext context) {
    final l10n = AppLocalizations.of(context);
    final theme = Theme.of(context);
    return Scaffold(
      body: SafeArea(
        child: Center(
          child: SingleChildScrollView(
            child: Column(
              mainAxisSize: MainAxisSize.min,
              children: [
                Text(l10n.appTitle, style: theme.textTheme.displayMedium),
                const SizedBox(height: 4),
                Text(l10n.homeSubtitle, style: theme.textTheme.bodyLarge),
                const SizedBox(height: 24),
                FilledButton(
                  key: const Key('new-match'),
                  onPressed: () {
                    // One session for each tap: a route can build its
                    // screen more than once.
                    final session = newSession();
                    Navigator.of(context).push(
                      MaterialPageRoute<void>(
                        builder: (context) => MatchScreen(session: session),
                      ),
                    );
                  },
                  child: Text(l10n.newMatch),
                ),
              ],
            ),
          ),
        ),
      ),
    );
  }
}
