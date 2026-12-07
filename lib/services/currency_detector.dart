// File: lib/services/currency_detector.dart
//
// Wrapper untuk model YOLOv8n (TFLite, INT8) hasil export dari notebook
// CRISP_DM_RupiahSense_YOLOv8. Menangani preprocessing, inferensi, dan
// decoding output (4 bbox + 11 skor kelas per anchor, format YOLOv8).

import 'dart:math';
import 'dart:typed_data';
import 'package:camera/camera.dart';

import 'package:tflite_flutter/tflite_flutter.dart';

/// Hasil satu deteksi mata uang.
class Detection {
  final int classId;
  final String className;
  final double confidence;
  final Rect box; // koordinat dalam pixel relatif ke gambar input (640x640)

  Detection({
    required this.classId,
    required this.className,
    required this.confidence,
    required this.box,
  });
}

/// Bounding box sederhana (x, y = pojok kiri atas).
class Rect {
  final double x, y, width, height;
  Rect(this.x, this.y, this.width, this.height);
}

/// Hasil deteksi beserta durasi per tahap (ms) dari Stopwatch lokal per-frame.
class DetectionResult {
  final Detection detection;
  final double preprocessingMs;
  final double inferenceMs;
  final double postprocessingMs;

  DetectionResult({
    required this.detection,
    required this.preprocessingMs,
    required this.inferenceMs,
    required this.postprocessingMs,
  });
}

class CurrencyDetector {
  static const List<String> classNames = [
    "Seribu Rupiah kertas",       // kertas_rp1000
    "Dua ribu Rupiah kertas",     // kertas_rp2000
    "Lima ribu Rupiah kertas",    // kertas_rp5000
    "Sepuluh ribu Rupiah kertas", // kertas_rp10000
    "Dua puluh ribu Rupiah kertas",   // kertas_rp20000
    "Lima puluh ribu Rupiah kertas",  // kertas_rp50000
    "Seratus ribu Rupiah kertas",     // kertas_rp100000
    "Seratus Rupiah koin",   // koin_rp100
    "Dua ratus Rupiah koin", // koin_rp200
    "Lima ratus Rupiah koin",// koin_rp500
    "Seribu Rupiah koin",    // koin_rp1000
  ];

  static const int inputSize = 640; // imgsz saat export
  static const double confidenceThreshold = 0.35;
  static const double iouThreshold = 0.45; // untuk NMS

  late Interpreter _interpreter;
  bool _isLoaded = false;
  bool _isInputFloat32 = false;
  bool _isOutputFloat32 = false;

  // Parameter kuantisasi INT8 (diambil otomatis dari tensor model)
  late double _inputScale;
  late int _inputZeroPoint;
  late double _outputScale;
  late int _outputZeroPoint;

  bool get isLoaded => _isLoaded;

  /// Load model dari assets. Panggil sekali saat aplikasi start.
  Future<void> loadModel() async {
    _interpreter = await Interpreter.fromAsset(
      'assets/models/best_int8.tflite',
    );

    final inputTensor = _interpreter.getInputTensor(0);
    final outputTensor = _interpreter.getOutputTensor(0);

    print("Input Tensor Type: ${inputTensor.type}");
    print("Output Tensor Type: ${outputTensor.type}");

    final typeStr = inputTensor.type.toString().toLowerCase();
    _isInputFloat32 = typeStr.contains('float32') || typeStr.contains('float');

    final outTypeStr = outputTensor.type.toString().toLowerCase();
    _isOutputFloat32 = outTypeStr.contains('float32') || outTypeStr.contains('float');

    // Ambil parameter kuantisasi (quantize=8 -> model INT8 punya scale/zero_point)
    final inputQuant = inputTensor.params;
    final outputQuant = outputTensor.params;

    print("Input Quant Scale: ${inputQuant.scale}, Zero Point: ${inputQuant.zeroPoint}");
    print("Output Quant Scale: ${outputQuant.scale}, Zero Point: ${outputQuant.zeroPoint}");

    _inputScale = inputQuant.scale;
    _inputZeroPoint = inputQuant.zeroPoint;
    _outputScale = outputQuant.scale;
    _outputZeroPoint = outputQuant.zeroPoint;

    _isLoaded = true;
  }

  /// Jalankan deteksi pada satu frame kamera.
  /// Mengembalikan deteksi dengan confidence tertinggi setelah NMS,
  /// atau null kalau tidak ada objek yang lolos threshold.
  Future<Detection?> detect(CameraImage cameraImage) async {
    final result = await detectWithTiming(cameraImage);
    return result?.detection;
  }

  /// Sama seperti [detect], namun juga mengembalikan durasi lokal per-frame
  /// (preprocessing, inferensi, postprocessing) dalam milidetik.
  Future<DetectionResult?> detectWithTiming(CameraImage cameraImage) async {
    if (!_isLoaded) return null;

    final preSw = Stopwatch()..start();
    final outputShape = _interpreter.getOutputTensor(0).shape;
    final numChannels = outputShape[1]; // 15
    final numAnchors = outputShape[2]; // 8400

    final infSw = Stopwatch();
    final postSw = Stopwatch();
    List<Detection> detections;
    final dynamic inputBuffer = _isInputFloat32 
        ? _preprocessCameraImageToFloat32(cameraImage) 
        : _preprocessCameraImageToInt8(cameraImage);

    if (_isOutputFloat32) {
      final List reshapedOutput = List.filled(1 * numChannels * numAnchors, 0.0)
          .reshape([1, numChannels, numAnchors]);
      final List reshapedInput =
          (inputBuffer as List).reshape([1, inputSize, inputSize, 3]);
      preSw.stop();

      infSw.start();
      _interpreter.run(
        reshapedInput,
        reshapedOutput,
      );
      infSw.stop();

      postSw.start();
      detections = _decodeOutputFloat32(
        reshapedOutput,
        numChannels,
        numAnchors,
      );
    } else {
      final List reshapedOutput = List.filled(1 * numChannels * numAnchors, 0)
          .reshape([1, numChannels, numAnchors]);
      final List reshapedInput =
          (inputBuffer as List).reshape([1, inputSize, inputSize, 3]);
      preSw.stop();

      infSw.start();
      _interpreter.run(
        reshapedInput,
        reshapedOutput,
      );
      infSw.stop();

      postSw.start();
      detections = _decodeOutputInt8(
        reshapedOutput,
        numChannels,
        numAnchors,
      );
    }

    if (detections.isEmpty) {
      postSw.stop();
      return null;
    }

    // 6. NMS untuk hilangkan box yang tumpang tindih
    final finalDetections = _nonMaxSuppression(detections);

    if (finalDetections.isEmpty) {
      postSw.stop();
      return null;
    }

    // 7. Kembalikan deteksi dengan confidence tertinggi
    finalDetections.sort((a, b) => b.confidence.compareTo(a.confidence));
    postSw.stop();

    return DetectionResult(
      detection: finalDetections.first,
      preprocessingMs: preSw.elapsedMicroseconds / 1000.0,
      inferenceMs: infSw.elapsedMicroseconds / 1000.0,
      postprocessingMs: postSw.elapsedMicroseconds / 1000.0,
    );
  }

  // --- Preprocessing: CameraImage (YUV420) -> Float32List (Resized 640x640 & Rotated 90° CW) ---
  Float32List _preprocessCameraImageToFloat32(CameraImage cameraImage) {
    final int srcWidth = cameraImage.width;
    final int srcHeight = cameraImage.height;

    final yPlane = cameraImage.planes[0];
    final uPlane = cameraImage.planes[1];
    final vPlane = cameraImage.planes[2];

    final yBuffer = yPlane.bytes;
    final uBuffer = uPlane.bytes;
    final vBuffer = vPlane.bytes;

    final int yRowStride = yPlane.bytesPerRow;
    final int uvRowStride = uPlane.bytesPerRow;
    final int uvPixelStride = uPlane.bytesPerPixel ?? 1;

    final Float32List buffer = Float32List(inputSize * inputSize * 3);
    int destIdx = 0;

    // Mapping arrays untuk rotasi 90 derajat searah jarum jam & resize ke 640x640:
    // dest(x, y) -> src(x_src, y_src)
    // x_src = (y * srcWidth) ~/ 640
    // y_src = ((640 - 1 - x) * srcHeight) ~/ 640
    final Int32List srcXMap = Int32List(inputSize);
    for (int y = 0; y < inputSize; y++) {
      srcXMap[y] = (y * srcWidth) ~/ inputSize;
    }

    final Int32List srcYMap = Int32List(inputSize);
    for (int x = 0; x < inputSize; x++) {
      srcYMap[x] = ((inputSize - 1 - x) * srcHeight) ~/ inputSize;
    }

    for (int y = 0; y < inputSize; y++) {
      final int srcX = srcXMap[y];
      final int uvColOffset = (srcX >> 1) * uvPixelStride;

      for (int x = 0; x < inputSize; x++) {
        final int srcY = srcYMap[x];
        
        final int yIndex = srcY * yRowStride + srcX;
        final int uvIndex = (srcY >> 1) * uvRowStride + uvColOffset;

        if (yIndex >= yBuffer.length || uvIndex >= uBuffer.length || uvIndex >= vBuffer.length) {
          buffer[destIdx++] = 0.0;
          buffer[destIdx++] = 0.0;
          buffer[destIdx++] = 0.0;
          continue;
        }

        final int yVal = yBuffer[yIndex];
        final int uVal = uBuffer[uvIndex];
        final int vVal = vBuffer[uvIndex];

        // Konversi YUV -> RGB dengan integer arithmetic (BT.601)
        final int c = yVal - 16;
        final int d = uVal - 128;
        final int e = vVal - 128;

        int r = (298 * c + 409 * e + 128) >> 8;
        int g = (298 * c - 100 * d - 208 * e + 128) >> 8;
        int b = (298 * c + 516 * d + 128) >> 8;

        buffer[destIdx++] = (r < 0 ? 0 : (r > 255 ? 255 : r)) / 255.0;
        buffer[destIdx++] = (g < 0 ? 0 : (g > 255 ? 255 : g)) / 255.0;
        buffer[destIdx++] = (b < 0 ? 0 : (b > 255 ? 255 : b)) / 255.0;
      }
    }

    return buffer;
  }

  // --- Preprocessing: CameraImage (YUV420) -> Int8List (Resized 640x640 & Rotated 90° CW & Quantized) ---
  Int8List _preprocessCameraImageToInt8(CameraImage cameraImage) {
    final int srcWidth = cameraImage.width;
    final int srcHeight = cameraImage.height;

    final yPlane = cameraImage.planes[0];
    final uPlane = cameraImage.planes[1];
    final vPlane = cameraImage.planes[2];

    final yBuffer = yPlane.bytes;
    final uBuffer = uPlane.bytes;
    final vBuffer = vPlane.bytes;

    final int yRowStride = yPlane.bytesPerRow;
    final int uvRowStride = uPlane.bytesPerRow;
    final int uvPixelStride = uPlane.bytesPerPixel ?? 1;

    final Int8List buffer = Int8List(inputSize * inputSize * 3);
    int destIdx = 0;

    final Int32List srcXMap = Int32List(inputSize);
    for (int y = 0; y < inputSize; y++) {
      srcXMap[y] = (y * srcWidth) ~/ inputSize;
    }

    final Int32List srcYMap = Int32List(inputSize);
    for (int x = 0; x < inputSize; x++) {
      srcYMap[x] = ((inputSize - 1 - x) * srcHeight) ~/ inputSize;
    }

    for (int y = 0; y < inputSize; y++) {
      final int srcX = srcXMap[y];
      final int uvColOffset = (srcX >> 1) * uvPixelStride;

      for (int x = 0; x < inputSize; x++) {
        final int srcY = srcYMap[x];
        
        final int yIndex = srcY * yRowStride + srcX;
        final int uvIndex = (srcY >> 1) * uvRowStride + uvColOffset;

        if (yIndex >= yBuffer.length || uvIndex >= uBuffer.length || uvIndex >= vBuffer.length) {
          buffer[destIdx++] = 0;
          buffer[destIdx++] = 0;
          buffer[destIdx++] = 0;
          continue;
        }

        final int yVal = yBuffer[yIndex];
        final int uVal = uBuffer[uvIndex];
        final int vVal = vBuffer[uvIndex];

        final int c = yVal - 16;
        final int d = uVal - 128;
        final int e = vVal - 128;

        int r = (298 * c + 409 * e + 128) >> 8;
        int g = (298 * c - 100 * d - 208 * e + 128) >> 8;
        int b = (298 * c + 516 * d + 128) >> 8;

        r = r < 0 ? 0 : (r > 255 ? 255 : r);
        g = g < 0 ? 0 : (g > 255 ? 255 : g);
        b = b < 0 ? 0 : (b > 255 ? 255 : b);

        buffer[destIdx++] = _quantize(r / 255.0, _inputScale, _inputZeroPoint);
        buffer[destIdx++] = _quantize(g / 255.0, _inputScale, _inputZeroPoint);
        buffer[destIdx++] = _quantize(b / 255.0, _inputScale, _inputZeroPoint);
      }
    }

    return buffer;
  }

  int _quantize(double value, double scale, int zeroPoint) {
    final q = (value / scale).round() + zeroPoint;
    return q.clamp(-128, 127);
  }

  double _dequantize(int value, double scale, int zeroPoint) {
    return (value - zeroPoint) * scale;
  }

  // --- Decode output model Float32 jadi list Detection ---
  List<Detection> _decodeOutputFloat32(
    List reshapedOutput,
    int numChannels,
    int numAnchors,
  ) {
    final List<Detection> results = [];
    final int numClasses = numChannels - 4;
    double maxScoreInFrame = 0.0;
    int maxClassInFrame = -1;

    final List<dynamic> output2D = reshapedOutput[0];

    for (int a = 0; a < numAnchors; a++) {
      final double cx = output2D[0][a];
      final double cy = output2D[1][a];
      final double w = output2D[2][a];
      final double h = output2D[3][a];

      // Cari kelas dengan skor tertinggi
      double bestScore = 0;
      int bestClass = -1;
      for (int c = 0; c < numClasses; c++) {
        final double score = output2D[4 + c][a];
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestScore > maxScoreInFrame) {
        maxScoreInFrame = bestScore;
        maxClassInFrame = bestClass;
      }

      if (bestClass >= 0 && bestScore >= confidenceThreshold) {
        results.add(Detection(
          classId: bestClass,
          className: classNames[bestClass],
          confidence: bestScore,
          box: Rect(
            (cx - w / 2) * inputSize,
            (cy - h / 2) * inputSize,
            w * inputSize,
            h * inputSize,
          ),
        ));
      }
    }
    print("Max confidence in frame (Float32): $maxScoreInFrame for class $maxClassInFrame (${maxClassInFrame >= 0 ? classNames[maxClassInFrame] : 'N/A'})");
    return results;
  }

  // --- Decode output model Int8 jadi list Detection ---
  List<Detection> _decodeOutputInt8(
    List reshapedOutput,
    int numChannels,
    int numAnchors,
  ) {
    final List<Detection> results = [];
    final int numClasses = numChannels - 4;
    double maxScoreInFrame = 0.0;
    int maxClassInFrame = -1;

    final List<dynamic> output2D = reshapedOutput[0];

    for (int a = 0; a < numAnchors; a++) {
      final double cx = _dequantize(output2D[0][a], _outputScale, _outputZeroPoint);
      final double cy = _dequantize(output2D[1][a], _outputScale, _outputZeroPoint);
      final double w = _dequantize(output2D[2][a], _outputScale, _outputZeroPoint);
      final double h = _dequantize(output2D[3][a], _outputScale, _outputZeroPoint);

      // Cari kelas dengan skor tertinggi
      double bestScore = 0;
      int bestClass = -1;
      for (int c = 0; c < numClasses; c++) {
        final double score = _dequantize(output2D[4 + c][a], _outputScale, _outputZeroPoint);
        if (score > bestScore) {
          bestScore = score;
          bestClass = c;
        }
      }

      if (bestScore > maxScoreInFrame) {
        maxScoreInFrame = bestScore;
        maxClassInFrame = bestClass;
      }

      if (bestClass >= 0 && bestScore >= confidenceThreshold) {
        results.add(Detection(
          classId: bestClass,
          className: classNames[bestClass],
          confidence: bestScore,
          box: Rect(
            (cx - w / 2) * inputSize,
            (cy - h / 2) * inputSize,
            w * inputSize,
            h * inputSize,
          ),
        ));
      }
    }
    print("Max confidence in frame (Int8): $maxScoreInFrame for class $maxClassInFrame (${maxClassInFrame >= 0 ? classNames[maxClassInFrame] : 'N/A'})");
    return results;
  }

  // --- Non-Max Suppression sederhana ---
  List<Detection> _nonMaxSuppression(List<Detection> detections) {
    detections.sort((a, b) => b.confidence.compareTo(a.confidence));
    final List<Detection> selected = [];
    final List<bool> suppressed = List.filled(detections.length, false);

    for (int i = 0; i < detections.length; i++) {
      if (suppressed[i]) continue;
      selected.add(detections[i]);

      for (int j = i + 1; j < detections.length; j++) {
        if (suppressed[j]) continue;
        if (_iou(detections[i].box, detections[j].box) > iouThreshold) {
          suppressed[j] = true;
        }
      }
    }
    return selected;
  }

  double _iou(Rect a, Rect b) {
    final x1 = max(a.x, b.x);
    final y1 = max(a.y, b.y);
    final x2 = min(a.x + a.width, b.x + b.width);
    final y2 = min(a.y + a.height, b.y + b.height);

    final interW = max(0.0, x2 - x1);
    final interH = max(0.0, y2 - y1);
    final interArea = interW * interH;

    final unionArea = (a.width * a.height) + (b.width * b.height) - interArea;
    if (unionArea <= 0) return 0;
    return interArea / unionArea;
  }

  void dispose() {
    if (_isLoaded) {
      _interpreter.close();
    }
  }
}
