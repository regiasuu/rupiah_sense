// File: lib/services/tts_service.dart
//
// Membacakan hasil deteksi lewat suara (Text-to-Speech), dengan jeda waktu
// (cooldown) supaya tidak membacakan nominal yang sama berulang-ulang
// tiap frame, dan supaya suara sebelumnya tidak tertimpa/terputus.

import 'package:flutter_tts/flutter_tts.dart';

class TtsService {
  final FlutterTts _tts = FlutterTts();

  String? _lastSpokenLabel;
  DateTime _lastSpokenTime = DateTime.fromMillisecondsSinceEpoch(0);

  // Jeda minimum sebelum boleh mengucapkan label yang SAMA lagi.
  static const Duration _sameLabelCooldown = Duration(seconds: 3);

  Future<void> init() async {
    await _tts.setLanguage("id-ID");
    await _tts.setSpeechRate(0.5); // agak pelan biar jelas didengar
    await _tts.setPitch(1.0);
    await _tts.setVolume(1.0);
  }

  /// Bacakan label deteksi. Kalau label sama dengan sebelumnya dan belum
  /// melewati cooldown, tidak diucapkan ulang (biar tidak berisik/spam).
  Future<void> speakDetection(String label) async {
    final now = DateTime.now();
    final isSameLabel = label == _lastSpokenLabel;
    final cooldownPassed = now.difference(_lastSpokenTime) > _sameLabelCooldown;

    if (isSameLabel && !cooldownPassed) {
      return; // skip, masih dalam cooldown untuk label yang sama
    }

    _lastSpokenLabel = label;
    _lastSpokenTime = now;

    // Hentikan ucapan sebelumnya dulu (kalau masih bicara) baru ucapkan yang baru
    await _tts.stop();
    await _tts.speak(label);
  }

  Future<void> speakCustom(String text) async {
    await _tts.stop();
    await _tts.speak(text);
  }

  void dispose() {
    _tts.stop();
  }
}
