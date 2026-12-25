import 'dart:convert';

import 'move_net.dart';
import 'trained_net.g.dart';

/// The move network of the expert bot of the bot ladder: the weight file
/// that `trained_net.g.dart` holds, read at the first use in each isolate.
///
/// `tool/embed_net.dart` writes that file from a weight file of the
/// training, see tools/train/README.md.
final MoveNet trainedNet = MoveNet.fromBytes(base64Decode(trainedNetBase64));
