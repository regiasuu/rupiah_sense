// File: lib/main.dart
//
// Entry point aplikasi RupiahSense.

import 'package:flutter/material.dart';
import 'screens/camera_screen.dart';

void main() {
  runApp(const RupiahSenseApp());
}

class RupiahSenseApp extends StatelessWidget {
  const RupiahSenseApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp(
      title: 'RupiahSense',
      debugShowCheckedModeBanner: false,
      theme: ThemeData(
        brightness: Brightness.dark,
        primarySwatch: Colors.green,
        // Ukuran teks default agak besar untuk mendukung pengguna low-vision
        textTheme: const TextTheme(
          bodyMedium: TextStyle(fontSize: 18),
        ),
      ),
      home: const CameraScreen(),
    );
  }
}
