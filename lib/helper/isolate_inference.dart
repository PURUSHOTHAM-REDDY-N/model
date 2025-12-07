/*
 * Copyright 2023 The TensorFlow Authors. All Rights Reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *             http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

import 'dart:io';
import 'dart:isolate';
import 'package:camera/camera.dart';
import 'package:image/image.dart' as image_lib;
import 'package:image_classification_mobilenet/image_utils.dart';
import 'package:tflite_flutter/tflite_flutter.dart';

class IsolateInference {
  static const String _debugName = "TFLITE_INFERENCE";
  final ReceivePort _receivePort = ReceivePort();
  late Isolate _isolate;
  late SendPort _sendPort;

  SendPort get sendPort => _sendPort;

  Future<void> start() async {
    _isolate = await Isolate.spawn<SendPort>(entryPoint, _receivePort.sendPort,
        debugName: _debugName);
    _sendPort = await _receivePort.first;
  }

  Future<void> close() async {
    _isolate.kill(priority: Isolate.immediate);
    _receivePort.close();
  }

  static void entryPoint(SendPort sendPort) async {
    final port = ReceivePort();
    sendPort.send(port.sendPort);

    await for (final InferenceModel isolateModel in port) {
      image_lib.Image? img;
      if (isolateModel.isCameraFrame()) {
        img = ImageUtils.convertCameraImage(isolateModel.cameraImage!);
      } else {
        img = isolateModel.image;
      }

      // Resize to model input size
      image_lib.Image imageInput = image_lib.copyResize(
        img!,
        width: isolateModel.inputShape[1],
        height: isolateModel.inputShape[2],
      );

      // Rotate camera frame on Android if needed
      if (Platform.isAndroid && isolateModel.isCameraFrame()) {
        imageInput = image_lib.copyRotate(imageInput, angle: 90);
      }

      // Load interpreter
      final interpreter =
          Interpreter.fromAddress(isolateModel.interpreterAddress);
      final inputType = interpreter.getInputTensors().first.type;
      final outputTensor = interpreter.getOutputTensors().first;

      // Prepare input
      dynamic inputTensor4D;

      if (inputType == TensorType.uint8) {
        // Keep integers for uint8 model
        inputTensor4D = List.generate(
          1,
          (_) => List.generate(
            imageInput.height,
            (y) => List.generate(
              imageInput.width,
              (x) {
                final pixel = imageInput.getPixel(x, y);
                return [pixel.r, pixel.g, pixel.b]; // int
              },
            ),
          ),
        );
      } else if (inputType == TensorType.float32) {
        // Normalize to [0,1] for float32 model
        inputTensor4D = List.generate(
          1,
          (_) => List.generate(
            imageInput.height,
            (y) => List.generate(
              imageInput.width,
              (x) {
                final pixel = imageInput.getPixel(x, y);
                return [
                  pixel.r / 255.0,
                  pixel.g / 255.0,
                  pixel.b / 255.0
                ]; // double
              },
            ),
          ),
        );
      } else {
        throw Exception("Unsupported input tensor type: $inputType");
      }

      // Prepare output
      dynamic output;
      if (outputTensor.type == TensorType.uint8) {
        output = [List<int>.filled(outputTensor.shape[1], 0)];
      } else if (outputTensor.type == TensorType.float32) {
        output = [List<double>.filled(outputTensor.shape[1], 0.0)];
      } else {
        throw Exception("Unsupported output tensor type: ${outputTensor.type}");
      }

      // Run inference
      interpreter.run(inputTensor4D, output);

      // Convert output to classification map
      final result = output.first;
      double maxScore = (result is List<int>)
          ? result.reduce((a, b) => a + b).toDouble()
          : (result as List<double>).reduce((a, b) => a + b);

      final classification = <String, double>{};
      for (var i = 0; i < result.length; i++) {
        if ((result[i] as num) != 0) {
          classification[isolateModel.labels[i]] =
              (result[i] as num).toDouble() / maxScore;
        }
      }

      // Send back result
      isolateModel.responsePort.send(classification);
    }
  }
}

class InferenceModel {
  CameraImage? cameraImage;
  image_lib.Image? image;
  int interpreterAddress;
  List<String> labels;
  List<int> inputShape;
  List<int> outputShape;
  late SendPort responsePort;

  InferenceModel(this.cameraImage, this.image, this.interpreterAddress,
      this.labels, this.inputShape, this.outputShape);

  bool isCameraFrame() => cameraImage != null;
}
