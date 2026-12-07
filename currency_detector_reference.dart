
// File: lib/services/currency_detector.dart
// Referensi struktur integrasi model TFLite ke Flutter untuk RupiahSense

import "package:tflite_flutter/tflite_flutter.dart";

class CurrencyDetector {
  late Interpreter _interpreter;

  final List<String> classNames = [
    "kertas_rp1000", "kertas_rp2000", "kertas_rp5000", "kertas_rp10000",
    "kertas_rp20000", "kertas_rp50000", "kertas_rp100000",
    "koin_rp100", "koin_rp200", "koin_rp500", "koin_rp1000",
  ];

  Future<void> loadModel() async {
    _interpreter = await Interpreter.fromAsset("assets/rupiahsense_int8.tflite");
  }

  void dispose() {
    _interpreter.close();
  }
}
