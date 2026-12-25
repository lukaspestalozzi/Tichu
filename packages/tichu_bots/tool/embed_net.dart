// Writes a weight file of the move network as Dart code: the bots package
// then holds the network of the expert bot, and `createBot` builds that
// bot from its specification alone, with no file at run time (AD-7).
//
//   dart run packages/tichu_bots/tool/embed_net.dart \
//       tools/train/models/v3-step4-256x3.bin
//
// Run it from the root of the repository, with the path of the weight file
// as git has it: the written file names its source, and a test compares the
// two. The tool writes packages/tichu_bots/lib/src/neural/trained_net.g.dart.
import 'dart:convert';
import 'dart:io';

import 'package:tichu_bots/src/neural/move_net.dart';

const String _target = 'packages/tichu_bots/lib/src/neural/trained_net.g.dart';

/// The characters of one line of the text: the lines stay under 80 columns.
const int _lineLength = 72;

void main(List<String> arguments) {
  if (arguments.length != 1) {
    stderr.writeln('Usage: embed_net.dart <weight file>');
    exitCode = 64;
    return;
  }
  final source = arguments.single;
  final bytes = File(source).readAsBytesSync();
  // Throws for a file that the network of this code cannot read.
  MoveNet.fromBytes(bytes);
  final text = base64Encode(bytes);
  final out = StringBuffer()
    ..writeln('// Written by tool/embed_net.dart. Do not edit: run the tool.')
    ..writeln('// dart format off')
    ..writeln()
    ..writeln('/// The weight file of the move network that this file holds,')
    ..writeln('/// as a path from the root of the repository.')
    ..writeln("const String trainedNetSource = '$source';")
    ..writeln()
    ..writeln('/// The bytes of that file in base64.')
    ..writeln('const String trainedNetBase64 =');
  for (var start = 0; start < text.length; start += _lineLength) {
    final end = start + _lineLength < text.length
        ? start + _lineLength
        : text.length;
    out.writeln(
      "    '${text.substring(start, end)}'${end == text.length ? ';' : ''}",
    );
  }
  File(_target).writeAsStringSync(out.toString());
  stdout.writeln('$_target: ${bytes.length} bytes of $source');
}
