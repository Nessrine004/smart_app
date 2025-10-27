import 'dart:io';
import 'dart:math' as math;
import 'package:flutter/material.dart';
import 'package:flutter/services.dart' show rootBundle;
import 'package:image_picker/image_picker.dart';
import 'package:image/image.dart' as img;
import 'package:tflite_flutter/tflite_flutter.dart';

/// FruitsClassifierPage (tflite_flutter)
/// - Loads `assets/models/fruits_model.tflite` and `assets/models/fruits_model.txt`
/// - Classifies image from gallery or camera
///
/// pubspec.yaml:
/// dependencies:
///   image_picker: ^1.0.7
///   image: ^4.2.0
///   tflite_flutter: ^0.10.4
///
/// flutter:
///   assets:
///     - assets/models/fruits_model.tflite
///     - assets/models/fruits_model.txt
class FruitsClassifierPage extends StatefulWidget {
  const FruitsClassifierPage({super.key});

  @override
  State<FruitsClassifierPage> createState() => _FruitsClassifierPageState();
}

class _FruitsClassifierPageState extends State<FruitsClassifierPage> {
  final _picker = ImagePicker();

  Interpreter? _interpreter;
  List<String> _labels = [];
  bool _loadingModel = true;

  File? _imageFile;
  bool _running = false;
  String? _topLabel;
  double? _topScore;
  List<Map<String, dynamic>> _all = [];

  // Cached model IO info
  late List<int> _inputShape;  // [1, h, w, c]
  late TfLiteType _inputType;  // float32 or uint8
  late List<int> _outputShape; // [1, numLabels]
  late TfLiteType _outputType;

  @override
  void initState() {
    super.initState();
    _load();
  }

  @override
  void dispose() {
    _interpreter?.close();
    super.dispose();
  }

  Future<void> _load() async {
    setState(() => _loadingModel = true);
    try {
      // Load labels
      final raw = await rootBundle.loadString('assets/models/fruits_model.txt');
      _labels = raw
          .split('\n')
          .map((l) => l.trim())
          .where((l) => l.isNotEmpty)
          .toList();

      // Load interpreter from asset
      _interpreter = await Interpreter.fromAsset(
        'assets/models/fruits_model.tflite',
        // options: InterpreterOptions()..threads = 2,
      );

      // Cache IO info
      final inputTensor = _interpreter!.getInputTensor(0);
      final outputTensor = _interpreter!.getOutputTensor(0);
      _inputShape = inputTensor.shape;
      _inputType = inputTensor.type;
      _outputShape = outputTensor.shape;
      _outputType = outputTensor.type;
      // Optional: guard labels length
      if (_outputShape.last != _labels.length) {
        // Not fatal; just inform user
        // ignore: use_build_context_synchronously
        ScaffoldMessenger.of(context).showSnackBar(
          SnackBar(
            content: Text(
              'Note: labels count (${_labels.length}) != model outputs (${_outputShape.last}).',
            ),
          ),
        );
      }
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Failed to load model: $e')),
      );
    } finally {
      if (mounted) setState(() => _loadingModel = false);
    }
  }

  Future<void> _pickGallery() async {
    final x = await _picker.pickImage(source: ImageSource.gallery);
    if (x == null) return;
    await _classify(File(x.path));
  }

  Future<void> _pickCamera() async {
    final x = await _picker.pickImage(source: ImageSource.camera);
    if (x == null) return;
    await _classify(File(x.path));
  }

  Future<void> _classify(File imageFile) async {
    if (_interpreter == null) return;

    setState(() {
      _imageFile = imageFile;
      _running = true;
      _topLabel = null;
      _topScore = null;
      _all = [];
    });

    try {
      // 1) Read & preprocess
      final bytes = await imageFile.readAsBytes();
      img.Image? decoded = img.decodeImage(bytes);
      if (decoded == null) {
        throw 'Unsupported image format';
      }

      final h = _inputShape[1];
      final w = _inputShape[2];
      final c = _inputShape[3];
      if (c != 3) {
        throw 'Expected 3-channel RGB input, got $c';
      }

      // Center-crop to square, then resize to (w,h)
      decoded = _centerCropSquare(decoded);
      final resized = img.copyResize(decoded, width: w, height: h);

      // Build input tensor
      Object inputTensor;
      if (_inputType == TfLiteType.float32) {
        // float32 normalized [0,1]
        final input = List.generate(
          1,
          (_) => List.generate(
            h,
            (y) => List.generate(
              w,
              (x) {
                final p = resized.getPixel(x, y);
                final r = img.getRed(p) / 255.0;
                final g = img.getGreen(p) / 255.0;
                final b = img.getBlue(p) / 255.0;
                return [r, g, b];
              },
            ),
          ),
        );
        inputTensor = input;
      } else {
        // uint8 [0,255]
        final input = List.generate(
          1,
          (_) => List.generate(
            h,
            (y) => List.generate(
              w,
              (x) {
                final p = resized.getPixel(x, y);
                final r = img.getRed(p);
                final g = img.getGreen(p);
                final b = img.getBlue(p);
                return [r, g, b];
              },
            ),
          ),
        );
        inputTensor = input;
      }

      // 2) Prepare output tensor
      final numLabels = _outputShape.last;
      Object outputTensor;
      if (_outputType == TfLiteType.float32) {
        outputTensor = List.generate(1, (_) => List.filled(numLabels, 0.0));
      } else {
        outputTensor = List.generate(1, (_) => List.filled(numLabels, 0));
      }

      // 3) Run inference
      _interpreter!.run(inputTensor, outputTensor);

      // 4) Parse results
      List<double> scores;
      if (_outputType == TfLiteType.float32) {
        scores = (outputTensor as List)[0].cast<double>();
      } else {
        // quantized outputs (uint8) -> map to double for display
        final List<int> q = (outputTensor as List)[0].cast<int>();
        scores = q.map((e) => e.toDouble()).toList();
      }

      // Align labels count if mismatched
      final int take = math.min(scores.length, _labels.length);
      final results = List.generate(take, (i) {
        return {
          'label': _labels[i],
          'score': scores[i],
          'index': i,
        };
      });

      // Softmax if it looks like logits (heuristic)
      final double sum = scores.take(take).fold(0.0, (a, b) => a + b);
      final bool looksLikeProb = (sum > 0.95 && sum < 1.05);
      if (!looksLikeProb && _outputType == TfLiteType.float32) {
        final exp = results.map((m) => math.exp((m['score'] as double))).toList();
        final s = exp.fold(0.0, (a, b) => a + b);
        for (int i = 0; i < results.length; i++) {
          results[i]['score'] = exp[i] / (s == 0 ? 1 : s);
        }
      }

      results.sort((a, b) =>
          (b['score'] as double).compareTo(a['score'] as double));

      final best = results.isNotEmpty ? results.first : null;

      if (!mounted) return;
      setState(() {
        _all = results
            .map((e) => {
                  'label': e['label'],
                  'confidence': (e['score'] as double),
                  'index': e['index'],
                })
            .toList();
        _topLabel = best?['label'] as String?;
        _topScore = (best?['score'] as double?);
      });
    } catch (e) {
      if (!mounted) return;
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Classification failed: $e')),
      );
    } finally {
      if (mounted) setState(() => _running = false);
    }
  }

  img.Image _centerCropSquare(img.Image src) {
    if (src.width == src.height) return src;
    final size = math.min(src.width, src.height);
    final x0 = ((src.width - size) / 2).floor();
    final y0 = ((src.height - size) / 2).floor();
    return img.copyCrop(src, x0, y0, size, size);
  }

  Widget _preview() {
    if (_imageFile == null) {
      return const SizedBox(
        height: 220,
        child: Center(
          child: Text(
            'Pick an image or use the camera to classify.',
            textAlign: TextAlign.center,
          ),
        ),
      );
    }
    return ClipRRect(
      borderRadius: BorderRadius.circular(16),
      child: Image.file(_imageFile!, height: 240, width: double.infinity, fit: BoxFit.cover),
    );
  }

  Widget _resultCard() {
    if (_running) {
      return const ListTile(
        leading: SizedBox(
          width: 24, height: 24,
          child: CircularProgressIndicator(strokeWidth: 3),
        ),
        title: Text('Running inference…'),
      );
    }
    if (_topLabel == null) {
      return const ListTile(
        leading: Icon(Icons.info_outline),
        title: Text('No prediction yet'),
        subtitle: Text('Select an image to see results.'),
      );
    }
    final conf = _topScore != null ? (_topScore! * 100).toStringAsFixed(1) : '—';
    return Card(
      elevation: 0,
      color: Colors.green.withOpacity(0.06),
      shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(16)),
      child: ListTile(
        leading: const Icon(Icons.eco),
        title: Text('Prediction: $_topLabel'),
        subtitle: Text('Confidence: $conf%'),
      ),
    );
  }

  Widget _allResults() {
    if (_all.isEmpty) return const SizedBox.shrink();
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        const Padding(
          padding: EdgeInsets.fromLTRB(4, 8, 4, 4),
          child: Text('Top results', style: TextStyle(fontWeight: FontWeight.w600)),
        ),
        ..._all.take(5).map((m) {
          final label = m['label'] as String;
          final conf = (m['confidence'] as double) * 100.0;
          return ListTile(
            dense: true,
            contentPadding: const EdgeInsets.symmetric(horizontal: 8),
            title: Text(label),
            trailing: Text('${conf.toStringAsFixed(1)}%'),
          );
        }),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Scaffold(
      appBar: AppBar(
        title: const Text('Fruits Classifier (TFLite Flutter)'),
        actions: [
          IconButton(
            tooltip: 'Reload model',
            onPressed: _load,
            icon: _loadingModel
                ? const Padding(
                    padding: EdgeInsets.all(8.0),
                    child: SizedBox(width: 18, height: 18, child: CircularProgressIndicator(strokeWidth: 2)),
                  )
                : const Icon(Icons.refresh),
          ),
        ],
      ),
      body: ListView(
        padding: const EdgeInsets.all(16),
        children: [
          _preview(),
          const SizedBox(height: 12),
          _resultCard(),
          _allResults(),
          const SizedBox(height: 24),
          Row(
            children: [
              Expanded(
                child: ElevatedButton.icon(
                  onPressed: _loadingModel ? null : _pickGallery,
                  icon: const Icon(Icons.photo_library),
                  label: const Text('Gallery'),
                  style: ElevatedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  ),
                ),
              ),
              const SizedBox(width: 12),
              Expanded(
                child: OutlinedButton.icon(
                  onPressed: _loadingModel ? null : _pickCamera,
                  icon: const Icon(Icons.photo_camera),
                  label: const Text('Camera'),
                  style: OutlinedButton.styleFrom(
                    padding: const EdgeInsets.symmetric(vertical: 14),
                    side: BorderSide(color: theme.colorScheme.primary),
                    shape: RoundedRectangleBorder(borderRadius: BorderRadius.circular(14)),
                  ),
                ),
              ),
            ],
          ),
          const SizedBox(height: 8),
          if (_imageFile != null)
            TextButton.icon(
              onPressed: () => setState(() {
                _imageFile = null;
                _topLabel = null;
                _topScore = null;
                _all = [];
              }),
              icon: const Icon(Icons.clear),
              label: const Text('Clear'),
            ),
        ],
      ),
    );
  }
}
