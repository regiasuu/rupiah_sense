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

  // Callback sekali-pakai untuk menandai saat audio TTS mulai terdengar
  // (diikat ke Stopwatch lokal per-frame dari pemanggil).
  int _utteranceSeq = 0;
  int? _pendingUtteranceToken;
  void Function()? _pendingOnStart;

  // Jeda minimum sebelum boleh mengucapkan label yang SAMA lagi.
  static const Duration _sameLabelCooldown = Duration(seconds: 3);

  Future<void> init() async {
    await _tts.setLanguage("id-ID");
    await _tts.setSpeechRate(0.5); // agak pelan biar jelas didengar
    await _tts.setPitch(1.0);
    await _tts.setVolume(1.0);
    _tts.setStartHandler(() {
      final callback = _pendingOnStart;
      _pendingOnStart = null;
      _pendingUtteranceToken = null;
      callback?.call();
    });
  }

  /// Bacakan label deteksi. Kalau label sama dengan sebelumnya dan belum
  /// melewati cooldown, tidak diucapkan ulang (biar tidak berisik/spam).
  Future<void> speakDetection(
    String label, {
    void Function()? onStart,
  }) async {
    final now = DateTime.now();
    final isSameLabel = label == _lastSpokenLabel;
    final cooldownPassed = now.difference(_lastSpokenTime) > _sameLabelCooldown;

    if (isSameLabel && !cooldownPassed) {
      return; // skip, masih dalam cooldown untuk label yang sama
    }

    _lastSpokenLabel = label;
    _lastSpokenTime = now;

    final int token = ++_utteranceSeq;
    _pendingOnStart = null;
    _pendingUtteranceToken = null;

    // Hentikan ucapan sebelumnya dulu (kalau masih bicara) baru ucapkan yang baru
    await _tts.stop();

    if (onStart != null && _utteranceSeq == token) {
      _pendingOnStart = onStart;
      _pendingUtteranceToken = token;
    }

    final dynamic result = await _tts.speak(label);
    if (result == 0 && _pendingUtteranceToken == token) {
      _pendingOnStart = null;
      _pendingUtteranceToken = null;
    }
  }

  Future<void> speakCustom(String text) async {
    _utteranceSeq++;
    _pendingOnStart = null;
    _pendingUtteranceToken = null;
    await _tts.stop();
    await _tts.speak(text);
  }

  void dispose() {
    _utteranceSeq++;
    _pendingOnStart = null;
    _pendingUtteranceToken = null;
    _tts.stop();
  }
}
