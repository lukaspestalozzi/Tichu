import 'dart:io';

import 'package:tichu_table/tichu_table.dart';

/// The simulation runner: `dart run tichu_table:simulate --matches 1000
/// --seed 1`. See [simulationUsage].
Future<void> main(List<String> arguments) async {
  exitCode = await simulate(arguments, out: stdout, err: stderr);
}
