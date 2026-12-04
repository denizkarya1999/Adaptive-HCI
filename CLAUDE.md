# CLAUDE.md

Guidance for Claude Code when working in this repository. The root `README.md` describes the
project and its folders, and `Xamera/README.md` describes version 1.0.1 of the Android app
and how it was built and verified. This file covers what you need to build, test and change
the code safely.

## What this is

Adaptive-HCI is a senior design project for human-computer interaction with an LED glove. The
glove's LEDs blink an on-off keying (OOK) code, a phone films them, and the Android app Xamera
follows the light and recognizes the letter or digit that the hand draws.

This repository is a fork of `zaynabmourtada/Adaptive-HCI` on GitHub. Work is pushed to the
fork (the `origin` remote), not to the upstream repository. The history shows upstream
taking changes through pull requests from the fork's `main` branch.

The repository mixes several parts:

- `Xamera/`: the Android app (Kotlin, Camera2, View Binding), built with Gradle.
- `Arduino/`: two glove sketches, `optimized_glove/optimized_glove.ino` and
  `original_6_nodes_v2/original_6_nodes_v2.ino`. They have no command-line build; open them
  in the Arduino IDE.
- `Letter & Digit Inference/`: Python scripts that train, test and convert the classifiers.
- `YOLO/`: Python tools, trained models and sample data for the glove detector.
- `Proof of Concept/`: early Python experiments. `Documents & Other/`: course documents.

Facts about Xamera: application ID and namespace `com.developer27.xamera`; SDK levels min 26,
target 34, compile 34; Gradle 8.9 (wrapper), Android Gradle Plugin 8.7.1, Kotlin 1.9.22;
`versionName` 1.0.1, `versionCode` 2.

## Commands

Run the Android commands from `Xamera/`:

```bash
bash gradlew :app:assembleRelease :app:testDebugUnitTest :app:lintDebug
bash gradlew :app:assembleDebug :app:assembleDebugAndroidTest
```

- `gradlew` is committed without the executable bit, so start it with `bash`.
- `Xamera/README.md` asks for JDK 17 or newer, Android SDK Platform 34 and Build Tools 34.0.0.
  Set `sdk.dir` in `local.properties`, which is not committed.
- The only JVM unit test is the placeholder `ExampleUnitTest`. The real checks are the
  instrumented `ProcessingRegressionTest` and `CameraLifecycleRegressionTest`. They need a
  phone; `Xamera/README.md` gives the `adb` commands that install and start them.
- Each Python script is run directly and takes no command-line arguments. There are no
  automated tests for the Python code; `test_*.py` and `*_test.py` are not test suites.

## Where things are

- `Xamera/app/src/main/java/com/developer27/xamera/`: the activities at the top level,
  `camera/` (camera session and raw recording) and `videoprocessing/` (detection, traces,
  image and video export).
- `Xamera/app/src/main/assets/`: three TensorFlow Lite models (`YOLOv3_float32.tflite`,
  `DigitRecog_float32.tflite`, `LetterRecog_float32.tflite`), loaded by name in
  `MainActivity.kt`, plus 3D model and shader files.
- `Letter & Digit Inference/`: `Model Converter (PT - TFL)/` holds `PTH_ONXX/` and
  `ONXX_TFLITE/`, each with a `requirements.txt`; `Trained Models/` holds the classifiers.
- `YOLO/Tools/`: `AutoLabeler/`, `Model Converter (PT - TFL)/` and the two benchmark folders.
- `YOLO/Trained Models/<run>/`: `best.pt`, `args.yaml` and the training plots of four runs.

## Things to know before changing code

- **`Xamera/OpenCV-4.10.0/` is not built.** `Xamera/settings.gradle.kts` includes only `:app`,
  and OpenCV 4.10.0 comes from Maven. The folder is the old local SDK copy and most of the
  repository's size. Do not edit it.
- **The AR screen is a prebuilt library.** `Xamera/app/libs/ar-app-release.aar` supplies
  `SharedCameraActivity`. Its source is not in this repository.
- **ARM only.** `abiFilters` is `armeabi-v7a` and `arm64-v8a`. Camera, model and AR behavior
  must be checked on a phone. `Xamera/README.md` records what was verified, what was not, and
  the pixel range each model expects.
- **Release signing.** The release build type uses the debug signing configuration.
- **Python scripts use fixed paths next to themselves.** The YOLO tools read `best.pt` or
  `best_float32.tflite` and an `input/` folder beside the script; none of these is committed.
  The `best.pt` files are in `YOLO/Trained Models/<run>/`.
- **Training data is partly missing.** The training scripts read unpacked folders under
  `Letter & Digit Inference/Training Data/`. The Xamera datasets are committed only as ZIP
  files, and the `10000 DIDA` and `Chars74K` datasets are not committed at all.
- **The root README names two files that do not exist:**
  `Letter & Digit Inference/requirements.txt` and `YOLO/requirements.txt`. The only such files
  are in the two converter folders and `Proof of Concept/OOK Detection & Occlusion/`.
- **Glove sketches.** `optimized_glove.ino` drives LEDs on pins 6, 2 and 5 at
  `shutterRate = 6000.0` Hz, and only the `LED_3` line is active; the other two are commented
  out. `original_6_nodes_v2.ino` uses pins 2 to 7. Neither sketch names a board.
- **Large binary files are plain Git files.** `.gitattributes` sends only `*.csv` and `*.apk`
  to LFS. Do not add large files, or move the existing ones, without being asked.
- **Android Studio rewrites tracked files in `Xamera/.idea/`.** Do not stage those changes.

## Writing style

Commit subjects are mixed, because several people wrote them. The fork's owner writes initials
and a date, then a sentence in the past tense, for example
"<DKA - May 23rd 2025> Added Export Functionality for Raw and Spline Trace Lines". The latest
commit is a plain imperative: "Fix Xamera startup, tracking lifecycle and media exports".
