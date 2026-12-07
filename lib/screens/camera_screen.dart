// File: lib/screens/camera_screen.dart
//
// Layar utama: menampilkan live feed kamera, menjalankan deteksi setiap
// beberapa frame (bukan tiap frame, biar tidak membebani CPU), dan
// membacakan hasilnya lewat TTS. UI didesain sederhana dan aksesibel
// (Semantics + kontras tinggi + teks besar) untuk pengguna tunanetra /
// low-vision.

import 'package:flutter/material.dart';
import 'package:camera/camera.dart';
import '../services/currency_detector.dart';
import '../services/tts_service.dart';

class CameraScreen extends StatefulWidget {
  const CameraScreen({super.key});

  @override
  State<CameraScreen> createState() => _CameraScreenState();
}

class _CameraScreenState extends State<CameraScreen> {
  CameraController? _cameraController;
  final CurrencyDetector _detector = CurrencyDetector();
  final TtsService _ttsService = TtsService();

  bool _isDetecting = false;
  bool _isModelLoaded = false;
  String _statusText = "Memuat model...";
  Detection? _lastDetection;

  // Supaya tidak semua frame diproses (berat) — proses 1 dari setiap N frame.
  int _frameSkipCounter = 0;
  static const int _frameSkipRate = 5;

  @override
  void initState() {
    super.initState();
    _initialize();
  }

  Future<void> _initialize() async {
    await _ttsService.init();
    await _detector.loadModel();

    final cameras = await availableCameras();
    final backCamera = cameras.firstWhere(
      (c) => c.lensDirection == CameraLensDirection.back,
      orElse: () => cameras.first,
    );

    _cameraController = CameraController(
      backCamera,
      ResolutionPreset.medium, // cukup untuk deteksi, lebih ringan dari high
      enableAudio: false,
    );

    await _cameraController!.initialize();

    setState(() {
      _isModelLoaded = true;
      _statusText = "Arahkan kamera ke uang kertas atau koin";
    });

    await _ttsService.speakCustom(
      "Aplikasi siap. Arahkan kamera ke uang kertas atau koin.",
    );

    _cameraController!.startImageStream(_processCameraFrame);
  }

  void _processCameraFrame(CameraImage image) async {
    final Stopwatch totalStopwatch = Stopwatch()..start();

    _frameSkipCounter++;
    if (_frameSkipCounter % _frameSkipRate != 0) return;
    if (_isDetecting) return;

    _isDetecting = true;
    try {
      final result = await _detector.detectWithTiming(image);

      if (result != null) {
        final detection = result.detection;
        setState(() {
          _lastDetection = detection;
          _statusText = detection.className;
        });

        bool logged = false;
        await _ttsService.speakDetection(
          detection.className,
          onStart: () {
            if (logged) return;
            logged = true;
            totalStopwatch.stop();
            final double totalMs = totalStopwatch.elapsedMicroseconds / 1000.0;
            debugPrint(
              'LAT,${detection.className},'
              '${result.preprocessingMs.toStringAsFixed(3)},'
              '${result.inferenceMs.toStringAsFixed(3)},'
              '${result.postprocessingMs.toStringAsFixed(3)},'
              '${totalMs.toStringAsFixed(3)}',
            );
          },
        );
      }
    } catch (e) {
      debugPrint("Error saat deteksi: $e");
    } finally {
      _isDetecting = false;
    }
  }

  @override
  void dispose() {
    _cameraController?.dispose();
    _detector.dispose();
    _ttsService.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      backgroundColor: Colors.black,
      body: SafeArea(
        child: Column(
          children: [
            // Preview kamera
            Expanded(
              flex: 3,
              child: _isModelLoaded && _cameraController != null
                  ? Semantics(
                      label: "Tampilan kamera untuk deteksi uang",
                      child: CameraPreview(_cameraController!),
                    )
                  : const Center(
                      child: CircularProgressIndicator(color: Colors.white),
                    ),
            ),

            // Panel status/hasil deteksi — kontras tinggi, teks besar,
            // dibungkus Semantics dengan liveRegion supaya TalkBack otomatis
            // membacakan perubahan tanpa perlu fokus manual.
            Expanded(
              flex: 1,
              child: Container(
                width: double.infinity,
                color: _lastDetection != null
                    ? Colors.green.shade800
                    : Colors.grey.shade900,
                padding: const EdgeInsets.all(24),
                child: Semantics(
                  liveRegion: true,
                  label: "Status deteksi: $_statusText",
                  child: Center(
                    child: Text(
                      _statusText,
                      textAlign: TextAlign.center,
                      style: const TextStyle(
                        color: Colors.white,
                        fontSize: 28,
                        fontWeight: FontWeight.bold,
                      ),
                    ),
                  ),
                ),
              ),
            ),

            // Tombol ulangi ucapan — berguna kalau pengguna belum sempat
            // dengar dengan jelas.
            Padding(
              padding: const EdgeInsets.all(16.0),
              child: Semantics(
                button: true,
                label: "Ulangi ucapan hasil deteksi terakhir",
                child: ElevatedButton.icon(
                  onPressed: _lastDetection != null
                      ? () => _ttsService.speakDetection(
                          _lastDetection!.className)
                      : null,
                  icon: const Icon(Icons.volume_up),
                  label: const Text(
                    "Ulangi Ucapan",
                    style: TextStyle(fontSize: 20),
                  ),
                  style: ElevatedButton.styleFrom(
                    minimumSize: const Size(double.infinity, 56),
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }
}
